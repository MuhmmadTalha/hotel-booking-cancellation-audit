# Hotel Booking Cancellation Audit

A machine-learning project that predicts hotel booking cancellations while examining how data leakage and train/test split choices can inflate model performance.

## Key findings

- Including `reservation_status` and `reservation_status_date` produces perfect scores across all models. These fields leak the outcome and must not be used for prediction.
- On the honest setting (chronological split + clean features), **Logistic Regression** was the best model by PR-AUC and F1:

  | Model | PR-AUC | ROC-AUC | F1 | Recall | Accuracy |
  |---|---|---|---|---|---|
  | Dummy (prior) | 0.331 | 0.500 | 0.000 | 0.000 | 0.669 |
  | **Logistic Regression** | **0.652** | 0.788 | **0.564** | **0.487** | **0.751** |
  | XGBoost | 0.640 | **0.793** | 0.534 | 0.443 | 0.743 |
  | LightGBM | 0.640 | 0.793 | 0.523 | 0.427 | 0.742 |
  | Random Forest | 0.624 | 0.792 | 0.504 | 0.396 | 0.741 |
  | Decision Tree | 0.592 | 0.765 | 0.509 | 0.427 | 0.726 |

- Hyperparameter tuning (RandomizedSearchCV with `TimeSeriesSplit`, scored on PR-AUC) gave only small gains: XGBoost 0.640 → 0.647 and LightGBM 0.640 → 0.643, still below Logistic Regression.
- A random train/test split inflated clean XGBoost PR-AUC from 0.640 to 0.717 (mean 0.715 ± 0.002 across 10 seeds), showing that random splitting overestimates real future performance. Tree models gained roughly 0.06 ROC-AUC from random splitting, while Logistic Regression was barely affected.
- The cancellation rate rises from about 25% in the training period to 33% in the test period, a real distribution shift that a random split hides.
- `lead_time`, `previous_cancellations`, `total_of_special_requests`, `market_segment`, and `adr` were the most influential features in both Random Forest importances and Logistic Regression coefficients.
- Features such as `country`, `deposit_type`, `assigned_room_type`, and `booking_changes` also increased performance, but their availability at prediction time should be carefully validated.

## Project goal

The goal is not only to predict cancellations, but to answer:

1. Can booking information predict cancellation?
2. Which model performs best using appropriate metrics?
3. How much do data leakage and split strategy inflate apparent performance?

## Dataset

The project uses the Hotel Booking Demand dataset from Kaggle:

`jessemostipak/hotel-booking-demand`

The dataset is downloaded locally with KaggleHub and is intentionally not included in this repository.

## Methodology

- Cleaned missing values, invalid bookings, and duplicates.
- Created date, total-night, and total-guest features.
- Compared three feature sets:
  - `leaky`: includes post-outcome fields, used only to demonstrate leakage.
  - `no_status`: removes definite leakage fields.
  - `clean`: uses a conservative set of features suitable for a realistic prediction setting.
- Compared chronological and random train/test splits.
- Evaluated Dummy Classifier, Logistic Regression, Decision Tree, Random Forest, XGBoost, and LightGBM.
- Tuned XGBoost and LightGBM with time-aware cross-validation.
- Used PR-AUC, ROC-AUC, precision, recall, F1, and calibration rather than accuracy alone.
- Inspected feature importances and Logistic Regression coefficients to interpret what drives cancellation risk.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_data.py
```

Then open `Hotel_Cancellation_Audit.ipynb` in VS Code, select the virtual-environment kernel, and run all cells.

## Outputs

- `audit_results.csv`: results for every split and feature-set comparison.
- `all_results.csv`: combined benchmark results.
- `robustness_audit.py`: repeated-seed, individual-feature-ablation, and rolling-cutoff checks.
- `results/robustness/`: robustness CSVs and the generated comparison plot.
- `Hotel_Cancellation_Audit.ipynb`: full analysis, visualizations, model training, and evaluation.

## Limitations

- Results come from one dataset containing two Portuguese hotels.
- A single chronological cutoff does not fully prove that the observed split difference generalizes.
- The test period (Feb–Aug 2017) does not cover every season, so winter performance is untested.
- Cost assumptions used for threshold selection are illustrative; a real hotel would need its own estimates.
- Some feature availability assumptions should be validated against a real hotel-booking workflow.

## Future work

- Validate on a second hotel dataset from a different region.
- Add SHAP for deeper feature-level explanations.
- Use real deployment costs from a hotel partner to set the decision threshold.

## Tools

Python, pandas, scikit-learn, XGBoost, LightGBM, matplotlib, seaborn, and KaggleHub.
