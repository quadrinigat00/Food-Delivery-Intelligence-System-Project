# Food Delivery Intelligence & Delay Prediction System

## Project overview

This project analyzes food-delivery operations and trains models to estimate
delivery delay and classify whether a delivered order will be late. It includes
data cleaning, Python data-structure/algorithm analyses, exploratory charts,
model evaluation, and an interactive Streamlit dashboard.

## Problem statement

Delivery teams need dispatch-time estimates to identify orders at risk of
arriving after their estimated delivery time. The project evaluates whether
the recorded order and dispatch context in the supplied dataset supports that
prediction. The models are decision-support estimates, not guaranteed
outcomes.

## Dataset

The original `Module08_Assessment_Food_Delivery_18000.xlsx` contains 18,000
orders and 22 columns. It records 17,805 delivered orders and 195 cancelled
orders, with no duplicate rows. Among delivered orders, 466 ratings are
missing. The source has 13,512 missing issue categories, which cleaning labels
as `No Issue`; missing ratings remain missing. The Excel source is preserved.

Run data cleaning to create delivered and cancelled CSV files and a data
quality report. Modelling uses delivered orders with valid delay and timestamp.

## Python data structures used

- Pandas DataFrames and Series for cleaning, grouping, and model inputs.
- Lists and tuples for feature definitions and ranked partner results.
- `defaultdict` for city aggregations and `Counter` for issue/weather counts.
- Sets for common restaurants across cities.
- `heapq` for most-delayed and earliest-order rankings.
- `deque` for the FIFO dispatch simulation.
- A `DeliveryOrder` class for the DSA dispatch simulation.

## Machine learning methodology

Two supervised tasks use a chronological 80/20 split by `Order_Timestamp`.
Preprocessing is fitted inside each model pipeline using only the training
partition. Numeric fields are median-imputed and standardized; categorical
fields are most-frequent-imputed and one-hot encoded with unknown categories
ignored. One-hot output is dense so it is compatible with every estimator,
including `HistGradientBoostingRegressor`.

The regression target is `Delivery_Delay_Min`; evaluated estimators are linear
regression, random forest regression, and histogram gradient boosting
regression. MAE, RMSE, and R² are reported; the selected model has the lowest
MAE.

The classification target is `Is_Late = Delivery_Delay_Min > 0`; evaluated
estimators are logistic regression and random forest classification. Accuracy,
precision, recall, F1, ROC-AUC, confusion matrices, and classification reports
are saved. The selected classifier ranks by F1 first, then ROC-AUC.

All listed post-delivery columns are excluded from model inputs:
`Actual_Delivery_Time_Min`, `Delivery_Delay_Min`, `Delivery_Performance`,
`Customer_Rating`, `Customer_Feedback`, `Issue_Category`, `Order_Status`,
`Is_Late`, and `Is_Severely_Late`. `Preparation_Time_Min` is also excluded:
this project assumes predictions are made at dispatch, before the preparation
duration is fully known. Order date/time-derived calendar fields are retained,
and the form uses dispatch-time context.

Tree-based feature importances are exported for the random forest regression
and classification models. Histogram gradient boosting does not expose
`feature_importances_` in the installed scikit-learn API.

## Model evaluation results

Model selection uses a chronological validation slice inside the 80% training
partition. Each selected pipeline is then refitted on all training rows. The
final chronological 20% is held out for reported test metrics and is not used
to select a model. Results show limited predictive performance: low R²
indicates that dispatch-time features explain little of the observed variation
in delivery delay. Do not interpret these models as accurate guarantees.

| Regression model | Validation MAE | Test MAE (minutes) | Test RMSE (minutes) | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression (selected) | 5.9133 | 5.7640 | 8.2618 | 0.0495 |
| Hist Gradient Boosting | 5.9151 | 5.7306 | 8.2473 | 0.0528 |
| Random Forest Regressor | 6.0184 | 5.8522 | 8.3563 | 0.0276 |

| Classification model | Validation F1 | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest Classifier (selected) | 0.6090 | 0.5732 | 0.6915 | 0.4829 | 0.5687 | 0.6249 |
| Logistic Regression | 0.5667 | 0.5875 | 0.7113 | 0.4916 | 0.5814 | 0.6331 |

Linear Regression and Random Forest Classification were selected using the
validation set. Histogram Gradient Boosting had slightly lower final test
MAE, and Logistic Regression had higher final test F1 and ROC-AUC, but those
test scores were not used for model selection. Confusion matrices and
per-class reports are saved in `reports/classification_details.json`.

## Installation

Use Python 3.10 or later. From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins scikit-learn to the tested version because the saved
Joblib pipelines contain fitted scikit-learn objects. Use the same `.venv`
interpreter for model training and the Streamlit server. `openpyxl` reads the
supplied Excel workbook.

## Execution

Run each analysis from the project root, in order:

```powershell
.\.venv\Scripts\python.exe src\data_cleaning.py
.\.venv\Scripts\python.exe src\dsa_analysis.py
.\.venv\Scripts\python.exe src\eda_analysis.py
.\.venv\Scripts\python.exe src\ml_prediction.py
```

The scripts write cleaned CSVs and interactive EDA charts under `outputs/`,
trained pipelines under `models/`, and reports, evaluation charts, and feature
importances under `reports/`.

## Streamlit application

After running cleaning and model training:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard includes dataset KPIs, city and partner comparisons, weather and
weekday/weekend analysis, customer satisfaction insights, filters, and a
dispatch-time prediction form. It loads the persisted regression and
classification pipelines. Prediction inputs are restricted to observed
numeric ranges and exclude preparation duration and post-delivery information.

## Project structure

```text
.
├── Module08_Assessment_Food_Delivery_18000.xlsx
├── app.py
├── src/
│   ├── data_cleaning.py
│   ├── dsa_analysis.py
│   ├── eda_analysis.py
│   └── ml_prediction.py
├── outputs/
│   ├── delivered_orders.csv
│   ├── cancelled_orders.csv
│   └── eda_charts/
├── models/
│   ├── best_regression_model.joblib
│   └── best_classification_model.joblib
├── reports/
│   ├── data_quality_report.txt
│   ├── regression_results.csv
│   ├── classification_results.csv
│   ├── classification_details.json
│   ├── best_models.json
│   └── feature-importance and model-evaluation charts
├── requirements.txt
└── README.md
```

## Limitations and future improvements

- The regression scores, especially R², indicate limited ability to explain
  delay variation. Use the model as a rough signal, not an assurance of
  on-time delivery or a precise estimate.
- Results reflect one dataset and a chronological holdout; performance may
  change for future periods, cities, partners, or operational policies.
- The dispatch-time availability of delivery partner, vehicle, weather,
  estimated time, and distance is an operational assumption. Confirm those
  fields are available at prediction time before production use.
- Preparation duration is unavailable at the assumed dispatch prediction
  point and is therefore excluded. A distinct post-preparation model would
  require a separately defined prediction point and evaluation.
- Future work could add time-based rolling validation, probability calibration,
  drift monitoring, additional dispatch-available signals, and operational
  tests before deployment.

## ZIP submission

The submission archive should contain the original workbook, source files,
requirements, README, and generated outputs/reports/models. Exclude `.venv`,
`__pycache__`, `.pyc`, temporary files, and editor caches. The original Excel
dataset must remain unchanged.