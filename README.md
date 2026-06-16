# F1 Podium Predictor — Foundation of Intelligent Systems

A machine learning project that predicts whether a Formula 1 driver will finish on the podium (top 3) based on the 2023 F1 season data, using a Random Forest classifier with hyperparameter tuning.

## Overview

This project demonstrates an end-to-end ML pipeline: fetching real-world F1 race data via the FastF1 API, preprocessing it, training a classifier, and evaluating its performance with visualizations.

**Problem type:** Binary classification  
**Target:** `is_podium` — 1 if a driver finishes in positions 1–3, 0 otherwise  
**Dataset:** All 22 races of the 2023 Formula 1 World Championship (440 records)

## Features Used

| Feature | Type | Description |
|---|---|---|
| `GridPosition` | Numerical | Starting position on the grid (1–20) |
| `TeamName` | Categorical | Constructor/team the driver races for |

## Project Structure

```
.
├── Project.py                  # Main application — data loading, processing, training, evaluation
├── F1 data collection.xlsx     # Exported raw dataset (auto-generated on first run)
├── class_imbalance_f1.png      # Bar chart of podium vs non-podium class distribution
├── confusion_matrix_f1.png     # Confusion matrix of model predictions
├── feature_importance_f1.png   # Top 10 most important predictive features
├── cache_dir/                  # FastF1 API cache (auto-populated on first run)
└── .venv/                      # Python virtual environment
```

## ML Pipeline

1. **Data Collection** — `F1DataLoader` fetches race results for all 22 rounds of the 2023 season using the FastF1 API. Results are cached locally to avoid repeated API calls.
2. **Preprocessing** — `F1DataProcessor` drops rows with missing position data, engineers the binary `is_podium` target, applies `StandardScaler` to `GridPosition`, and `OneHotEncoder` to `TeamName`.
3. **Model Training** — `F1PodiumPredictor` trains a `RandomForestClassifier` inside a `Pipeline`. Class imbalance is handled with `class_weight='balanced'`.
4. **Hyperparameter Tuning** — `GridSearchCV` with 3-fold cross-validation searches 18 parameter combinations, optimising for F1-score (more appropriate than accuracy for imbalanced data).
5. **Evaluation** — Classification report (precision, recall, F1-score) and confusion matrix are printed/saved.

### Hyperparameter Grid

| Parameter | Values Tested |
|---|---|
| `n_estimators` | 50, 100, 200 |
| `max_depth` | None, 5, 10 |
| `min_samples_split` | 2, 5 |

## Requirements

- Python 3.10+
- fastf1
- pandas
- numpy
- scikit-learn
- matplotlib
- tabulate
- openpyxl

## Setup & Usage

```bash
# Navigate to the project directory
cd "Foundation of Intelligent Systems Project"

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
.venv\Scripts\activate           # Windows

# Install dependencies
pip install fastf1 pandas scikit-learn matplotlib tabulate openpyxl

# Run the project
python Project.py
```

On the first run the script will fetch all 22 races from the FastF1 API (~30–60 seconds). Subsequent runs use the local cache and are near-instant.

## Output Files

| File | Description |
|---|---|
| `F1 data collection.xlsx` | Raw season dataset exported to Excel |
| `class_imbalance_f1.png` | Visualises the class imbalance between podium and non-podium results |
| `confusion_matrix_f1.png` | Shows true/false positives and negatives for the best model |
| `feature_importance_f1.png` | Ranks the top 10 features by their contribution to predictions |

## Key Design Decisions

- **`class_weight='balanced'`** — Podium finishes are inherently rare (3 out of 20 per race). Balancing prevents the model from simply predicting "no podium" for every driver.
- **F1-score as the CV metric** — Accuracy is misleading on imbalanced data; F1-score rewards both precision and recall.
- **Stratified train/test split** — Preserves the podium ratio in both the training and test sets.
