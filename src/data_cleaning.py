
"""
FOOD DELIVERY INTELLIGENCE & DELAY PREDICTION SYSTEM
Module: Data Cleaning and Feature Engineering
"""

from pathlib import Path

import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "Module08_Assessment_Food_Delivery_18000.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_excel(DATA_FILE)

    print("\n========== DATASET LOADED ==========")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])
    print("Duplicate rows:", df.duplicated().sum())

    return df


# --------------------------------------------------
# 3. DATA CLEANING
# --------------------------------------------------

def clean_dataset(df):

    df = df.copy()

    # Convert date and timestamp columns
    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], errors="coerce"
    )

    df["Order_Timestamp"] = pd.to_datetime(
        df["Order_Timestamp"], errors="coerce"
    )

    # Convert numeric columns safely
    numeric_columns = [
        "Delivery_Distance_KM",
        "Preparation_Time_Min",
        "Estimated_Delivery_Time_Min",
        "Actual_Delivery_Time_Min",
        "Delivery_Delay_Min",
        "Customer_Rating"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Replace missing issue categories
    df["Issue_Category"] = (
        df["Issue_Category"].fillna("No Issue")
    )

    # Separate delivered and cancelled orders
    status = df["Order_Status"].astype(str).str.strip().str.casefold()

    df_delivered = df[status == "delivered"].copy()
    df_cancelled = df[status == "cancelled"].copy()

    # Feature engineering
    df_delivered["Month"] = (
        df_delivered["Order_Date"].dt.month
    )

    df_delivered["Order_Hour"] = (
        df_delivered["Order_Timestamp"].dt.hour
    )

    # Peak hours: lunch and dinner
    df_delivered["Is_Peak_Hour"] = (
        df_delivered["Order_Hour"].between(12, 14)
        | df_delivered["Order_Hour"].between(18, 22)
    )

    # Delivery delay labels
    df_delivered["Is_Late"] = (
        df_delivered["Delivery_Delay_Min"] > 0
    )

    df_delivered["Is_Severely_Late"] = (
        df_delivered["Delivery_Performance"]
        .astype(str)
        .str.strip()
        .str.casefold()
        == "severely late"
    )

    # Day of week
    df_delivered["Day_of_Week"] = (
        df_delivered["Order_Date"].dt.day_name()
    )

    return df_delivered, df_cancelled


# --------------------------------------------------
# 4. DATA QUALITY REPORT
# --------------------------------------------------

def generate_report(original, delivered, cancelled):

    report = []

    report.append("FOOD DELIVERY DATA QUALITY REPORT")
    report.append("=" * 45)

    report.append(f"Original rows: {len(original)}")
    report.append(f"Original columns: {len(original.columns)}")
    report.append(
        f"Duplicate rows: {original.duplicated().sum()}"
    )

    report.append(f"Delivered orders: {len(delivered)}")
    report.append(f"Cancelled orders: {len(cancelled)}")

    report.append("\nMissing values in delivered dataset:")
    report.append(
        delivered.isnull().sum().to_string()
    )

    report.append("\nDelivery performance distribution:")
    report.append(
        delivered["Delivery_Performance"]
        .value_counts(dropna=False)
        .to_string()
    )

    report.append("\nCity-wise order counts:")
    report.append(
        delivered["City"]
        .value_counts()
        .to_string()
    )

    report.append("\nAverage delivery delay:")
    report.append(
        str(round(delivered["Delivery_Delay_Min"].mean(), 2))
    )

    report.append("\nAverage customer rating:")
    report.append(
        str(round(delivered["Customer_Rating"].mean(), 2))
    )

    report_text = "\n".join(report)

    report_path = REPORT_DIR / "data_quality_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print("\n========== DATA QUALITY REPORT ==========")
    print(report_text)


# --------------------------------------------------
# 5. SAVE PROCESSED DATA
# --------------------------------------------------

def save_data(delivered, cancelled):

    delivered_path = OUTPUT_DIR / "delivered_orders.csv"
    cancelled_path = OUTPUT_DIR / "cancelled_orders.csv"

    delivered.to_csv(delivered_path, index=False)
    cancelled.to_csv(cancelled_path, index=False)

    print("\n========== FILES SAVED ==========")
    print("Delivered:", delivered_path)
    print("Cancelled:", cancelled_path)


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nStarting Food Delivery Data Processing...")

    original_df = load_dataset()

    delivered_df, cancelled_df = clean_dataset(
        original_df
    )

    generate_report(
        original_df,
        delivered_df,
        cancelled_df
    )

    save_data(
        delivered_df,
        cancelled_df
    )

    print("\n===================================")
    print("DATA CLEANING COMPLETED SUCCESSFULLY")
    print("===================================")


if __name__ == "__main__":
    main()
