
"""
FOOD DELIVERY INTELLIGENCE & DELAY PREDICTION SYSTEM
Module: Machine Learning - Regression and Classification
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs" / "delivered_orders.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. PRE-DELIVERY FEATURES
# --------------------------------------------------

NUMERIC_FEATURES = [
    "Delivery_Distance_KM",
    "Estimated_Delivery_Time_Min",
    "Order_Hour",
    "Month",
    "Day_Number"
]

CATEGORICAL_FEATURES = [
    "Order_Channel",
    "Day_Type",
    "City",
    "Zone",
    "Restaurant",
    "Cuisine_Type",
    "Delivery_Partner",
    "Vehicle_Type",
    "Weather"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
POST_DELIVERY_COLUMNS = {
    "Actual_Delivery_Time_Min",
    "Delivery_Delay_Min",
    "Delivery_Performance",
    "Customer_Rating",
    "Customer_Feedback",
    "Issue_Category",
    "Order_Status",
    "Is_Late",
    "Is_Severely_Late"
}


# --------------------------------------------------
# 3. LOAD AND PREPARE DATA
# --------------------------------------------------

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run data_cleaning.py first."
        )

    df = pd.read_csv(DATA_FILE)

    df["Order_Timestamp"] = pd.to_datetime(
        df["Order_Timestamp"], errors="coerce"
    )

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], errors="coerce"
    )

    df["Order_Hour"] = df["Order_Timestamp"].dt.hour
    df["Month"] = df["Order_Date"].dt.month
    df["Day_Number"] = df["Order_Date"].dt.day_of_week

    df["Delivery_Delay_Min"] = pd.to_numeric(
        df["Delivery_Delay_Min"], errors="coerce"
    )

    df = df.dropna(
        subset=["Delivery_Delay_Min", "Order_Timestamp"]
    ).copy()

    df["Is_Late"] = (
        df["Delivery_Delay_Min"] > 0
    ).astype(int)

    missing_features = [
        column for column in FEATURES
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing input features: {missing_features}"
        )

    leaked_features = POST_DELIVERY_COLUMNS.intersection(FEATURES)
    if leaked_features:
        raise ValueError(
            f"Post-delivery columns cannot be model features: "
            f"{sorted(leaked_features)}"
        )

    return df


# --------------------------------------------------
# 4. PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


# --------------------------------------------------
# 5. CHRONOLOGICAL TRAIN / TEST SPLIT
# --------------------------------------------------

def chronological_split(df):

    df = df.sort_values(
        "Order_Timestamp",
        kind="stable"
    ).reset_index(drop=True)

    split_index = int(len(df) * 0.80)

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    X_train = train_df[FEATURES]
    X_test = test_df[FEATURES]

    return train_df, test_df, X_train, X_test


# --------------------------------------------------
# 6. REGRESSION MODELS
# --------------------------------------------------

def train_regression(X_train, X_test, y_train, y_test):

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            max_depth=15,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=20,
            random_state=42
        )
    }

    results = []
    trained_models = {}
    validation_split = int(len(X_train) * 0.80)
    if validation_split <= 0 or validation_split >= len(X_train):
        raise ValueError(
            "Not enough training rows for a chronological validation split."
        )
    X_fit = X_train.iloc[:validation_split]
    X_validation = X_train.iloc[validation_split:]
    y_fit = y_train.iloc[:validation_split]
    y_validation = y_train.iloc[validation_split:]

    for name, estimator in models.items():

        print(f"\nTraining regression: {name}")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", estimator)
        ])

        pipeline.fit(X_fit, y_fit)
        validation_predictions = pipeline.predict(X_validation)
        validation_mae = mean_absolute_error(
            y_validation, validation_predictions
        )
        validation_rmse = np.sqrt(
            mean_squared_error(y_validation, validation_predictions)
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "Validation_MAE": round(validation_mae, 4),
            "Validation_RMSE": round(validation_rmse, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2_Score": round(r2, 4)
        })

        trained_models[name] = pipeline

        print(
            f"MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | "
            f"R2: {r2:.4f} | "
            f"Validation MAE: {validation_mae:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        ["Validation_MAE", "Validation_RMSE"],
        kind="stable"
    )

    best_name = results_df.iloc[0]["Model"]

    return results_df, trained_models, best_name


# --------------------------------------------------
# 7. CLASSIFICATION MODELS
# --------------------------------------------------

def train_classification(
    X_train, X_test, y_train, y_test
):

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150,
            max_depth=15,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []
    trained_models = {}
    evaluation_details = {}
    validation_split = int(len(X_train) * 0.80)
    if validation_split <= 0 or validation_split >= len(X_train):
        raise ValueError(
            "Not enough training rows for a chronological validation split."
        )
    X_fit = X_train.iloc[:validation_split]
    X_validation = X_train.iloc[validation_split:]
    y_fit = y_train.iloc[:validation_split]
    y_validation = y_train.iloc[validation_split:]
    if y_fit.nunique() < 2 or y_validation.nunique() < 2:
        raise ValueError(
            "Both classes must be present in classification training "
            "and validation data."
        )

    for name, estimator in models.items():

        print(f"\nTraining classification: {name}")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", estimator)
        ])

        pipeline.fit(X_fit, y_fit)
        validation_predictions = pipeline.predict(X_validation)
        validation_probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]
        validation_f1 = f1_score(
            y_validation, validation_predictions, zero_division=0
        )
        validation_auc = roc_auc_score(
            y_validation, validation_probabilities
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        auc = roc_auc_score(
            y_test, probabilities
        )

        results.append({
            "Model": name,
            "Validation_F1_Score": round(validation_f1, 4),
            "Validation_ROC_AUC": round(validation_auc, 4),
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(auc, 4)
        })

        trained_models[name] = pipeline

        evaluation_details[name] = {
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=[0, 1]
            ).tolist(),
            "confusion_matrix_labels": ["Not late", "Late"],
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["Not late", "Late"],
                zero_division=0,
                output_dict=True
            )
        }

        print(
            f"Accuracy: {accuracy:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f} | "
            f"ROC-AUC: {auc:.4f} | "
            f"Validation F1: {validation_f1:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        ["Validation_F1_Score", "Validation_ROC_AUC"],
        ascending=[False, False],
        kind="stable"
    )

    best_name = results_df.iloc[0]["Model"]

    return (
        results_df,
        trained_models,
        evaluation_details,
        best_name
    )


# --------------------------------------------------
# 8. SAVE MODELS AND REPORTS
# --------------------------------------------------

def save_results(
    regression_results,
    classification_results,
    regression_models,
    classification_models,
    evaluation_details,
    best_regression,
    best_classification
):

    regression_results.to_csv(
        REPORT_DIR / "regression_results.csv",
        index=False
    )

    classification_results.to_csv(
        REPORT_DIR / "classification_results.csv",
        index=False
    )

    for task, models in (
        ("regression", regression_models),
        ("classification", classification_models)
    ):
        for model_name, pipeline in models.items():
            estimator = pipeline.named_steps["model"]
            if not hasattr(estimator, "feature_importances_"):
                continue

            feature_names = pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()
            importance = pd.DataFrame({
                "Feature": feature_names,
                "Importance": estimator.feature_importances_
            }).sort_values("Importance", ascending=False)
            model_slug = (
                model_name.lower()
                .replace(" ", "_")
                .replace("-", "_")
            )
            importance.to_csv(
                REPORT_DIR / f"feature_importance_{task}_{model_slug}.csv",
                index=False
            )

    joblib.dump(
        regression_models[best_regression],
        MODEL_DIR / "best_regression_model.joblib"
    )

    joblib.dump(
        classification_models[best_classification],
        MODEL_DIR / "best_classification_model.joblib"
    )

    with open(
        REPORT_DIR / "classification_details.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation_details,
            file,
            indent=4
        )

    regression_metrics = regression_results.loc[
        regression_results["Model"] == best_regression
    ].iloc[0].to_dict()
    classification_metrics = classification_results.loc[
        classification_results["Model"] == best_classification
    ].iloc[0].to_dict()
    summary = {
        "scikit_learn_version": sklearn.__version__,
        "split": "Chronological 80/20 by Order_Timestamp",
        "model_selection": (
            "Chronological validation split within training data; held-out "
            "test data is reserved for final evaluation"
        ),
        "prediction_point": "Dispatch; preparation duration excluded",
        "excluded_post_delivery_columns": [
            "Actual_Delivery_Time_Min",
            "Delivery_Delay_Min",
            "Delivery_Performance",
            "Customer_Rating",
            "Customer_Feedback",
            "Issue_Category",
            "Order_Status",
            "Is_Late",
            "Is_Severely_Late"
        ],
        "excluded_unavailable_at_dispatch": [
            "Preparation_Time_Min"
        ],
        "best_regression_model": best_regression,
        "best_regression_validation_metrics": {
            "MAE": regression_metrics["Validation_MAE"],
            "RMSE": regression_metrics["Validation_RMSE"]
        },
        "best_regression_metrics": regression_metrics,
        "best_classification_model": best_classification,
        "best_classification_validation_metrics": {
            "F1_Score": classification_metrics["Validation_F1_Score"],
            "ROC_AUC": classification_metrics["Validation_ROC_AUC"]
        },
        "best_classification_metrics": classification_metrics
    }

    with open(
        REPORT_DIR / "best_models.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    regression_chart = px.bar(
        regression_results,
        x="Model",
        y="MAE",
        text_auto=".3f",
        title="Held-out test regression comparison",
        labels={"MAE": "Test mean absolute error (minutes)"}
    )
    regression_chart.write_html(
        str(REPORT_DIR / "regression_model_comparison.html")
    )

    classification_chart = px.bar(
        classification_results,
        x="Model",
        y=["F1_Score", "ROC_AUC"],
        barmode="group",
        text_auto=".3f",
        title="Held-out test classification comparison",
        labels={"value": "Score", "variable": "Metric"}
    )
    classification_chart.update_yaxes(range=[0, 1])
    classification_chart.write_html(
        str(REPORT_DIR / "classification_model_comparison.html")
    )

# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("FOOD DELIVERY MACHINE LEARNING SYSTEM")
    print("=" * 60)

    df = load_data()

    print("\nTotal usable orders:", len(df))
    print(
        "Late orders:",
        int(df["Is_Late"].sum())
    )

    train_df, test_df, X_train, X_test = (
        chronological_split(df)
    )

    print("\nTraining orders:", len(train_df))
    print("Testing orders:", len(test_df))

    # Regression
    y_train_reg = train_df["Delivery_Delay_Min"]
    y_test_reg = test_df["Delivery_Delay_Min"]

    regression_results, regression_models, best_regression = (
        train_regression(
            X_train,
            X_test,
            y_train_reg,
            y_test_reg
        )
    )

    print("\n========== REGRESSION RESULTS ==========")
    print(regression_results.to_string(index=False))

    # Classification
    y_train_cls = train_df["Is_Late"]
    y_test_cls = test_df["Is_Late"]

    if y_train_cls.nunique() < 2 or y_test_cls.nunique() < 2:
        raise ValueError(
            "Both classes must be present in training and test data."
        )

    (
        classification_results,
        classification_models,
        evaluation_details,
        best_classification
    ) = train_classification(
        X_train,
        X_test,
        y_train_cls,
        y_test_cls
    )

    print("\n========== CLASSIFICATION RESULTS ==========")
    print(classification_results.to_string(index=False))

    # Save
    save_results(
        regression_results,
        classification_results,
        regression_models,
        classification_models,
        evaluation_details,
        best_regression,
        best_classification
    )

    print("\n========== BEST MODELS ==========")
    print("Regression:", best_regression)
    print("Classification:", best_classification)

    print("\nML TRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
