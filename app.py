"""Interactive dashboard and dispatch-time delivery predictions."""

from datetime import date, time
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.utils.validation import check_is_fitted

from src.ml_prediction import FEATURES


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Food Delivery Intelligence",
    page_icon=":material/local_shipping:",
    layout="wide"
)


@st.cache_data
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    delivered_path = OUTPUT_DIR / "delivered_orders.csv"
    cancelled_path = OUTPUT_DIR / "cancelled_orders.csv"
    if not delivered_path.exists() or not cancelled_path.exists():
        raise FileNotFoundError(
            "Processed order files are missing. Run "
            "`python src/data_cleaning.py` from the project root first."
        )

    delivered = pd.read_csv(delivered_path)
    cancelled = pd.read_csv(cancelled_path)
    delivered["Order_Timestamp"] = pd.to_datetime(
        delivered["Order_Timestamp"], errors="coerce"
    )
    delivered["Order_Date"] = pd.to_datetime(
        delivered["Order_Date"], errors="coerce"
    )
    delivered["Delivery_Delay_Min"] = pd.to_numeric(
        delivered["Delivery_Delay_Min"], errors="coerce"
    )
    delivered["Customer_Rating"] = pd.to_numeric(
        delivered["Customer_Rating"], errors="coerce"
    )
    return delivered, cancelled


def chart_bar(
    data: pd.DataFrame,
    category: str,
    value: str,
    alt: str,
    horizontal: bool = False
) -> None:
    if data.empty:
        st.info("There is no data for this selection.")
        return

    if horizontal:
        x_axis = {"type": "value", "name": value.replace("_", " ")}
        y_axis = {"type": "category"}
        encode = {"x": value, "y": category}
    else:
        x_axis = {"type": "category"}
        y_axis = {"type": "value", "name": value.replace("_", " ")}
        encode = {"x": category, "y": value}

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": data},
            "xAxis": x_axis,
            "yAxis": y_axis,
            "series": [{"type": "bar", "encode": encode}]
        },
        alt=alt
    )


def chart_grouped_bars(data: pd.DataFrame, category: str, alt: str) -> None:
    if data.empty or len(data.columns) < 2:
        st.info("There is no data for this selection.")
        return

    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": data},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "Average delay (minutes)"},
            "series": [
                {
                    "type": "bar",
                    "name": str(column),
                    "encode": {"x": category, "y": str(column)}
                }
                for column in data.columns
                if column != category
            ]
        },
        alt=alt
    )


def main() -> None:
    st.title("Food Delivery Intelligence")
    st.caption(
        "Historical delivery insights and dispatch-time delay predictions "
        "from the project dataset."
    )

    try:
        delivered, cancelled = load_dashboard_data()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    city_options = ["All cities"] + sorted(
        delivered["City"].dropna().astype(str).unique().tolist()
    )
    weather_options = ["All weather"] + sorted(
        delivered["Weather"].dropna().astype(str).unique().tolist()
    )
    with st.sidebar:
        st.header("Dashboard filters")
        selected_city = st.selectbox("City", city_options)
        selected_weather = st.selectbox("Weather", weather_options)
        st.caption("Filters affect historical summaries and charts only.")

    filtered = delivered
    if selected_city != "All cities":
        filtered = filtered[filtered["City"] == selected_city]
    if selected_weather != "All weather":
        filtered = filtered[filtered["Weather"] == selected_weather]

    if filtered.empty:
        st.warning("No delivered orders match the selected filters.")
    total_orders = len(delivered) + len(cancelled)
    late_rate = (
        float((filtered["Delivery_Delay_Min"] > 0).mean() * 100)
        if not filtered.empty else 0.0
    )
    average_delay = (
        float(filtered["Delivery_Delay_Min"].mean())
        if not filtered.empty else 0.0
    )
    average_rating = filtered["Customer_Rating"].mean()

    with st.container(horizontal=True):
        st.metric("Dataset orders", f"{total_orders:,}", border=True)
        st.metric("Delivered", f"{len(delivered):,}", border=True)
        st.metric("Cancelled", f"{len(cancelled):,}", border=True)
        st.metric("Filtered late rate", f"{late_rate:.1f}%", border=True)
        st.metric(
            "Average delay",
            f"{average_delay:.1f} min",
            border=True
        )

    st.subheader("Dataset insights")
    st.caption(
        f"Showing {len(filtered):,} delivered orders. "
        "Late means a recorded delivery delay greater than zero minutes."
    )
    if pd.notna(average_rating):
        st.metric(
            "Average customer rating",
            f"{average_rating:.2f} / 5",
            border=True
        )
    else:
        st.info("No customer ratings are available for this selection.")

    city_col, partner_col = st.columns(2)
    with city_col:
        st.subheader("City comparison")
        city_stats = (
            filtered.groupby("City", as_index=False)
            .agg(
                Average_Delay=("Delivery_Delay_Min", "mean"),
                Orders=("Order_ID", "count")
            )
            .sort_values("Average_Delay")
        )
        chart_bar(
            city_stats,
            "City",
            "Average_Delay",
            "Average delivery delay by city; lower bars indicate shorter delays"
        )

    with partner_col:
        st.subheader("Delivery partner comparison")
        partner_stats = (
            filtered.assign(
                Is_Late=filtered["Delivery_Delay_Min"] > 0
            )
            .groupby("Delivery_Partner", as_index=False)
            .agg(
                Late_Rate=("Is_Late", "mean"),
                Orders=("Order_ID", "count")
            )
        )
        partner_stats["Late_Rate"] *= 100
        partner_stats = partner_stats.sort_values("Late_Rate")
        chart_bar(
            partner_stats,
            "Delivery_Partner",
            "Late_Rate",
            "Late-order percentage by delivery partner",
            horizontal=True
        )

    st.subheader("Weather and weekend impact")
    weather_stats = (
        filtered.groupby(["Weather", "Day_Type"], as_index=False)
        .agg(Average_Delay=("Delivery_Delay_Min", "mean"))
    )
    weather_pivot = (
        weather_stats.pivot(
            index="Weather", columns="Day_Type", values="Average_Delay"
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    chart_grouped_bars(
        weather_pivot,
        "Weather",
        "Average delivery delay by weather and weekday or weekend"
    )

    st.subheader("Customer satisfaction")
    rating_col, issue_col = st.columns(2)
    with rating_col:
        rating_counts = (
            filtered.dropna(subset=["Customer_Rating"])
            .groupby("Customer_Rating", as_index=False)
            .size()
            .rename(columns={"size": "Orders"})
            .sort_values("Customer_Rating")
        )
        chart_bar(
            rating_counts,
            "Customer_Rating",
            "Orders",
            "Count of rated deliveries for each customer rating"
        )
    with issue_col:
        issue_ratings = (
            filtered.dropna(subset=["Customer_Rating"])
            .groupby("Issue_Category", as_index=False)
            .agg(
                Average_Rating=("Customer_Rating", "mean"),
                Rated_Orders=("Customer_Rating", "count")
            )
            .sort_values("Average_Rating")
        )
        chart_bar(
            issue_ratings,
            "Issue_Category",
            "Average_Rating",
            "Average customer rating by recorded issue category"
        )

    st.subheader("Dispatch-time delivery prediction")
    st.caption(
        "Preparation time and all post-delivery fields are excluded. "
        "Select only details known at dispatch; predictions are estimates, "
        "not guarantees."
    )
    with st.form("prediction_form"):
        order_date = st.date_input("Expected order date", value=date.today())
        order_time = st.time_input("Expected dispatch time", value=time(12, 0))
        numeric_col1, numeric_col2 = st.columns(2)
        distance = numeric_col1.number_input(
            "Delivery distance (km)",
            min_value=float(delivered["Delivery_Distance_KM"].min()),
            max_value=float(delivered["Delivery_Distance_KM"].max()),
            value=float(delivered["Delivery_Distance_KM"].median()),
            step=0.1
        )
        estimate = numeric_col2.number_input(
            "Estimated delivery time (minutes)",
            min_value=float(delivered["Estimated_Delivery_Time_Min"].min()),
            max_value=float(delivered["Estimated_Delivery_Time_Min"].max()),
            value=float(delivered["Estimated_Delivery_Time_Min"].median()),
            step=0.1
        )

        input_values: dict[str, object] = {
            "Delivery_Distance_KM": distance,
            "Estimated_Delivery_Time_Min": estimate,
            "Order_Hour": order_time.hour,
            "Month": order_date.month,
            "Day_Number": order_date.weekday(),
            "Day_Type": "Weekday" if order_date.weekday() < 5 else "Weekend"
        }
        category_columns = [
            "Order_Channel",
            "City",
            "Zone",
            "Restaurant",
            "Cuisine_Type",
            "Delivery_Partner",
            "Vehicle_Type",
            "Weather"
        ]
        category_cols = st.columns(2)
        for index, column in enumerate(category_columns):
            options = sorted(
                delivered[column].dropna().astype(str).unique().tolist()
            )
            if not options:
                st.error(f"No valid choices are available for {column}.")
                st.stop()
            input_values[column] = category_cols[index % 2].selectbox(
                column.replace("_", " "),
                options
            )
        submitted = st.form_submit_button(
            "Predict delivery delay and lateness",
            type="primary",
            width="stretch"
        )

    if submitted:
        numeric_values = [distance, estimate]
        if not all(np.isfinite(value) and value > 0 for value in numeric_values):
            st.error("Distance and estimated time must be finite positive values.")
        elif not set(FEATURES).issubset(input_values):
            st.error("Prediction inputs are incomplete; no prediction was made.")
        else:
            regression_path = MODEL_DIR / "best_regression_model.joblib"
            classification_path = MODEL_DIR / "best_classification_model.joblib"
            missing_models = [
                path.name for path in (regression_path, classification_path)
                if not path.exists()
            ]
            if missing_models:
                st.error(
                    "Trained prediction pipelines are missing: "
                    f"{', '.join(missing_models)}. Run "
                    "`.venv\\Scripts\\python.exe src\\ml_prediction.py` first."
                )
            else:
                metadata_path = BASE_DIR / "reports" / "best_models.json"
                if not metadata_path.is_file():
                    st.error(
                        "Model metadata is missing. Retrain both pipelines "
                        "with the project .venv interpreter."
                    )
                else:
                    metadata = json.loads(
                        metadata_path.read_text(encoding="utf-8")
                    )
                    trained_version = metadata.get("scikit_learn_version")
                    if trained_version != sklearn.__version__:
                        st.error(
                            "Saved models were trained with scikit-learn "
                            f"{trained_version}, but this Streamlit process "
                            f"uses {sklearn.__version__}. Run "
                            "`.venv\\Scripts\\python.exe "
                            "src\\ml_prediction.py`, then launch with "
                            "`.venv\\Scripts\\python.exe -m streamlit run app.py`."
                        )
                    else:
                        missing_inputs = [
                            column for column in FEATURES
                            if column not in input_values
                            or pd.isna(input_values[column])
                        ]
                        if missing_inputs:
                            st.error(
                                "Prediction inputs are missing or invalid: "
                                f"{', '.join(missing_inputs)}."
                            )
                        else:
                            prediction_input = pd.DataFrame(
                                [{
                                    column: input_values[column]
                                    for column in FEATURES
                                }]
                            )
                            regression_model = joblib.load(regression_path)
                            classification_model = joblib.load(
                                classification_path
                            )
                            for pipeline in (
                                regression_model,
                                classification_model
                            ):
                                preprocessor = pipeline.named_steps[
                                    "preprocessor"
                                ]
                                check_is_fitted(preprocessor)
                                check_is_fitted(
                                    preprocessor.named_transformers_[
                                        "numeric"
                                    ].named_steps["imputer"]
                                )
                                check_is_fitted(
                                    preprocessor.named_transformers_[
                                        "categorical"
                                    ].named_steps["imputer"]
                                )
                                check_is_fitted(
                                    preprocessor.named_transformers_[
                                        "categorical"
                                    ].named_steps["encoder"]
                                )

                            predicted_delay = float(
                                regression_model.predict(prediction_input)[0]
                            )
                            class_model = classification_model.named_steps[
                                "model"
                            ]
                            classes = list(class_model.classes_)
                            if 1 not in classes:
                                st.error(
                                    "The saved classifier does not contain "
                                    "the late-order class."
                                )
                            else:
                                late_index = classes.index(1)
                                late_probability = (
                                    classification_model.predict_proba(
                                        prediction_input
                                    )[0]
                                )
                                probability = float(
                                    late_probability[late_index]
                                )
                                is_late = bool(
                                    classification_model.predict(
                                        prediction_input
                                    )[0]
                                )
                                result_col1, result_col2 = st.columns(2)
                                result_col1.metric(
                                    "Predicted delivery delay",
                                    f"{predicted_delay:.1f} minutes"
                                )
                                result_col2.metric(
                                    "Late-order classification",
                                    "Late" if is_late else "Not late",
                                    f"{probability:.1%} estimated late probability"
                                )
                                st.caption(
                                    "The regression and classification outputs "
                                    "are separate model estimates and may not "
                                    "always agree."
                                )


main()