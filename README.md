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
- A random train/test split inflated clean XGBoost PR-AUC from 0.640 to 0.717 (mean 0.715 ± 0.002 across 10 seeds). The chronological score sits below all ten random-seed runs, a gap about 35 times the seed-to-seed standard deviation, and stays below the random-split mean at every cutoff from 50/50 to 90/10.
- After removing the definite leakers, random splitting inflated ROC-AUC by 0.055 to 0.069 for the tree-based models but only about 0.02 for Logistic Regression. On PR-AUC, Logistic Regression even dropped slightly under a random split (-0.011 on `clean`), partly because the random test set has fewer cancellations (27.5% against 33.1%).
- The cancellation rate rises from about 25% in the training period to 33% in the test period, a real distribution shift that a random split hides.
- Random Forest ranks `lead_time` first, followed by `total_of_special_requests`, `adr`, and `previous_cancellations`. Logistic Regression's largest coefficient is `required_car_parking_spaces` (strongly negative: guests who reserve parking almost always show up), followed by several individual `agent` IDs.
- In permutation importance, `agent` gives the largest PR-AUC drop (about 0.16). Agent IDs are specific to these two hotels, so this signal would not transfer to another property.
- `country`, `deposit_type`, `assigned_room_type`, and `booking_changes` were kept out of the clean set as risky. Adding them back raises performance, and `country` alone gives about two-thirds of their combined lift. The dataset's own authors excluded `country` because the hotel system defaults it to Portugal until check-in (Antonio et al., 2019).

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
- `reports/`: project report PDFs.
- `drive_link.txt`: Google Drive link to the project files.

## Limitations

- Results come from one dataset containing two Portuguese hotels (2015–2017) and may not generalise to other markets or to post-COVID booking behaviour.
- The test period (Feb–Aug 2017) does not cover every season, so winter performance is untested.
- PR-AUC depends on the share of cancellations in the test set, which differs between the two splits.
- Cost assumptions used for threshold selection (a false alarm costs twice a missed cancellation) are illustrative; a real hotel would need its own estimates.
- No external validation dataset was used. The robustness audit varied the split, not the data source.
- Some feature availability assumptions should be validated against a real hotel-booking workflow.

## Future work

- Validate on a second hotel dataset from a different region.
- Repeat the audit separately for the resort and city hotels.
- Add SHAP for booking-level explanations.
- Use real deployment costs from a hotel partner to set the decision threshold.

## Tools

Python, pandas, scikit-learn, XGBoost, LightGBM, matplotlib, seaborn, and KaggleHub.
