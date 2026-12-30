
"""
FOOD DELIVERY INTELLIGENCE & DELAY PREDICTION SYSTEM
Module: Exploratory Data Analysis (EDA)
"""

from pathlib import Path

import pandas as pd
import plotly.express as px


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs" / "delivered_orders.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "eda_charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THEME = "plotly_dark"


# --------------------------------------------------
# 2. LOAD PROCESSED DATA
# --------------------------------------------------

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run data_cleaning.py first."
        )

    df = pd.read_csv(DATA_FILE)

    print("\nEDA dataset loaded:", df.shape)

    return df


# --------------------------------------------------
# 3. SAVE INTERACTIVE CHARTS
# --------------------------------------------------

def save_chart(fig, filename):

    path = OUTPUT_DIR / filename

    fig.write_html(str(path))

    print("Chart saved:", filename)


# --------------------------------------------------
# 4. DELIVERY PERFORMANCE DISTRIBUTION
# --------------------------------------------------

def delivery_performance_analysis(df):

    performance = (
        df["Delivery_Performance"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("Performance")
        .reset_index(name="Orders")
    )

    fig = px.pie(
        performance,
        names="Performance",
        values="Orders",
        hole=0.55,
        title="Delivery Performance Distribution",
        template=THEME
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    save_chart(fig, "01_delivery_performance.html")


# --------------------------------------------------
# 5. MONTHLY DELIVERY DELAY TREND
# --------------------------------------------------

def monthly_delay_analysis(df):

    monthly = (
        df.groupby("Month", as_index=False)
        .agg(
            Average_Delay=("Delivery_Delay_Min", "mean"),
            Total_Orders=("Order_ID", "count")
        )
        .sort_values("Month")
    )

    month_names = [
        "January", "February", "March",
        "April", "May", "June",
        "July", "August", "September",
        "October", "November", "December"
    ]

    monthly["Month_Name"] = monthly["Month"].map(
        lambda month: month_names[int(month) - 1]
    )

    fig = px.line(
        monthly,
        x="Month_Name",
        y="Average_Delay",
        markers=True,
        title="Monthly Average Delivery Delay",
        labels={
            "Month_Name": "Month",
            "Average_Delay": "Average Delay (Minutes)"
        },
        template=THEME
    )

    fig.update_layout(
        xaxis_tickangle=-35
    )

    save_chart(fig, "02_monthly_delay_trend.html")


# --------------------------------------------------
# 6. CITY-WISE DELIVERY COMPARISON
# --------------------------------------------------

def city_analysis(df):

    city_stats = (
        df.groupby("City", as_index=False)
        .agg(
            Average_Delay=("Delivery_Delay_Min", "mean"),
            Late_Orders=("Is_Late", "sum"),
            Total_Orders=("Order_ID", "count")
        )
    )

    city_stats["Late_Rate"] = (
        city_stats["Late_Orders"]
        / city_stats["Total_Orders"] * 100
    )

    city_stats = city_stats.sort_values(
        "Average_Delay"
    )

    fig = px.bar(
        city_stats,
        x="City",
        y="Average_Delay",
        color="Late_Rate",
        text_auto=".2f",
        title="City-Wise Average Delivery Delay",
        labels={
            "Average_Delay": "Average Delay (Minutes)",
            "Late_Rate": "Late Rate (%)"
        },
        color_continuous_scale="Turbo",
        template=THEME
    )

    save_chart(fig, "03_city_comparison.html")


# --------------------------------------------------
# 7. DELIVERY PARTNER COMPARISON
# --------------------------------------------------

def partner_analysis(df):

    partner_stats = (
        df.groupby("Delivery_Partner", as_index=False)
        .agg(
            Average_Delay=("Delivery_Delay_Min", "mean"),
            Late_Orders=("Is_Late", "sum"),
            Total_Orders=("Order_ID", "count")
        )
    )

    partner_stats["Late_Rate"] = (
        partner_stats["Late_Orders"]
        / partner_stats["Total_Orders"] * 100
    )

    partner_stats = partner_stats.sort_values(
        "Average_Delay"
    )

    fig = px.bar(
        partner_stats,
        x="Average_Delay",
        y="Delivery_Partner",
        orientation="h",
        color="Late_Rate",
        text_auto=".2f",
        title="Delivery Partner Performance Comparison",
        labels={
            "Average_Delay": "Average Delay (Minutes)",
            "Delivery_Partner": "Delivery Partner",
            "Late_Rate": "Late Rate (%)"
        },
        color_continuous_scale="Turbo",
        template=THEME
    )

    save_chart(fig, "04_partner_comparison.html")


# --------------------------------------------------
# 8. WEATHER VS WEEKEND ANALYSIS
# --------------------------------------------------

def weather_weekend_analysis(df):

    weather_stats = (
        df.groupby(
            ["Weather", "Day_Type"],
            as_index=False
        )
        .agg(
            Average_Delay=("Delivery_Delay_Min", "mean"),
            Total_Orders=("Order_ID", "count"),
            Late_Orders=("Is_Late", "sum")
        )
    )

    weather_stats["Late_Rate"] = (
        weather_stats["Late_Orders"]
        / weather_stats["Total_Orders"] * 100
    )

    fig = px.bar(
        weather_stats,
        x="Weather",
        y="Average_Delay",
        color="Day_Type",
        barmode="group",
        title="Weather and Day Type Impact on Delivery Delay",
        labels={
            "Average_Delay": "Average Delay (Minutes)",
            "Weather": "Weather Condition",
            "Day_Type": "Day Type"
        },
        template=THEME
    )

    save_chart(fig, "05_weather_weekend_analysis.html")


# --------------------------------------------------
# 9. CUSTOMER RATING VS ISSUE CATEGORY
# --------------------------------------------------

def customer_rating_analysis(df):

    rating_data = df.dropna(
        subset=["Customer_Rating"]
    ).copy()

    rating_stats = (
        rating_data.groupby(
            "Issue_Category",
            as_index=False
        )
        .agg(
            Average_Rating=("Customer_Rating", "mean"),
            Feedback_Count=("Customer_Rating", "count")
        )
        .sort_values("Average_Rating")
    )

    fig = px.bar(
        rating_stats,
        x="Issue_Category",
        y="Average_Rating",
        color="Average_Rating",
        text_auto=".2f",
        title="Customer Rating Across Issue Categories",
        labels={
            "Issue_Category": "Issue Category",
            "Average_Rating": "Average Customer Rating"
        },
        color_continuous_scale="RdYlGn",
        template=THEME
    )

    fig.update_layout(
        xaxis_tickangle=-35,
        yaxis_range=[0, 5]
    )

    save_chart(fig, "06_customer_rating_analysis.html")


# --------------------------------------------------
# 10. NUMERICAL CORRELATION HEATMAP
# --------------------------------------------------

def correlation_analysis(df):

    numerical_columns = [
        "Delivery_Distance_KM",
        "Preparation_Time_Min",
        "Estimated_Delivery_Time_Min",
        "Actual_Delivery_Time_Min",
        "Delivery_Delay_Min",
        "Customer_Rating",
        "Month",
        "Order_Hour"
    ]

    numerical_data = df[
        numerical_columns
    ].apply(pd.to_numeric, errors="coerce")

    correlation_matrix = numerical_data.corr()

    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Numerical Feature Correlation Heatmap",
        template=THEME
    )

    save_chart(fig, "07_correlation_heatmap.html")

    correlation_matrix.to_csv(
        OUTPUT_DIR / "correlation_matrix.csv"
    )


# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n" + "=" * 55)
    print("FOOD DELIVERY EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    df = load_data()

    delivery_performance_analysis(df)

    monthly_delay_analysis(df)

    city_analysis(df)

    partner_analysis(df)

    weather_weekend_analysis(df)

    customer_rating_analysis(df)

    correlation_analysis(df)

    print("\n" + "=" * 55)
    print("ALL 7 EDA CHARTS GENERATED SUCCESSFULLY")
    print("Output folder:", OUTPUT_DIR)
    print("=" * 55)


if __name__ == "__main__":
    main()
