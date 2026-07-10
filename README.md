# Task 3 — Car Price Prediction with Machine Learning

## Objective

Predict automobile price using brand, horsepower, mileage, dimensions, engine characteristics, fuel system, body style, and other specifications.

## Dataset

- Source: UCI Automobile dataset (1985 Ward's Automotive Yearbook)
- Original rows: 205
- Rows with a known price target: 201
- Target range: approximately $5,118 to $45,400 in historical 1985 USD
- License: Creative Commons Attribution 4.0
- DOI: <https://doi.org/10.24432/C5B01C>

The local `automobile.csv` file is included, so no download is required.

## Preprocessing and Feature Engineering

- Converted `?` markers into missing values.
- Removed four rows without a target price.
- Imputed missing numeric values with the median.
- Imputed missing categories with the most frequent value.
- One-hot encoded brand and other categorical features.
- Standardized numeric features inside the model pipeline.
- Engineered:
  - power-to-weight ratio
  - approximate vehicle volume
  - average city/highway fuel efficiency

## Model Selection

The following regressors were compared with shuffled five-fold cross-validation:

| Model | CV MAE | CV R² |
|---|---:|---:|
| Gradient Boosting | **1,585.46** | **0.876** |
| Random Forest | 1,696.33 | 0.848 |
| Ridge Regression | 1,828.49 | 0.844 |
| Linear Regression | 1,869.02 | 0.843 |

Gradient Boosting had the lowest validation MAE and was selected before evaluating the test set.

## Final Test Result

| Metric | Value |
|---|---:|
| MAE | **$1,856.50** |
| RMSE | $2,674.28 |
| R² | **0.9415** |

![Actual versus predicted car prices](outputs/06_actual_vs_predicted.png)

## Run

From this directory:

```bash
python car_price_prediction.py
```

## Main Output Files

- `outputs/metrics.json` — final evaluation
- `outputs/missing_values.csv` — missing-data audit
- `outputs/model_comparison.csv` — cross-validation comparison
- `outputs/feature_importance.csv` — transformed feature importance
- `outputs/test_predictions.csv` — actual and predicted prices
- `outputs/best_car_price_model.joblib` — trained preprocessing/model pipeline
- Eight PNG visualizations covering cleaning, EDA, models, residuals, and importance

## Insights

- Engine size, curb weight, horsepower, drive configuration, and brand-related dummy variables are important price signals.
- Higher-priced cars are somewhat underpredicted, showing that rare luxury observations remain difficult for a small dataset.
- Brand differences are captured without target encoding, avoiding target leakage.

## Limitation

This dataset describes 1985 automobiles. The model demonstrates a correct machine-learning workflow but must not be presented as a current-market car valuation system.
