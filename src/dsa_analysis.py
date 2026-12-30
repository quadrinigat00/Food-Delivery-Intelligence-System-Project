
"""
FOOD DELIVERY INTELLIGENCE & DELAY PREDICTION SYSTEM
Module: Python Data Structures and Algorithms
"""

from pathlib import Path
from collections import defaultdict, Counter, deque
import heapq
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "outputs" / "delivered_orders.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD PROCESSED DATA
# --------------------------------------------------

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "delivered_orders.csv not found. "
            "Run data_cleaning.py first."
        )

    df = pd.read_csv(DATA_FILE)

    print("\nDataset loaded successfully.")
    print("Total delivered orders:", len(df))

    return df


# --------------------------------------------------
# 3. DEFAULTDICT: CITY-WISE AGGREGATION
# --------------------------------------------------

def city_wise_analysis(df):

    city_data = defaultdict(
        lambda: {
            "orders": 0,
            "total_delay": 0.0,
            "late_orders": 0
        }
    )

    for row in df.itertuples(index=False):

        city = row.City
        delay = row.Delivery_Delay_Min

        if pd.isna(delay):
            continue

        city_data[city]["orders"] += 1
        city_data[city]["total_delay"] += delay

        if delay > 0:
            city_data[city]["late_orders"] += 1

    results = {}

    for city, values in city_data.items():

        count = values["orders"]

        results[city] = {
            "orders": count,
            "average_delay": round(
                values["total_delay"] / count, 2
            ),
            "late_rate": round(
                values["late_orders"] / count * 100, 2
            )
        }

    print("\n========== CITY-WISE ANALYSIS ==========")

    for city, values in results.items():
        print(city, ":", values)

    return results


# --------------------------------------------------
# 4. SET: COMMON RESTAURANTS ACROSS ALL CITIES
# --------------------------------------------------

def common_restaurants_analysis(df):

    city_restaurants = {}

    for city, group in df.groupby("City"):

        city_restaurants[city] = set(
            group["Restaurant"].dropna().unique()
        )

    if not city_restaurants:
        common_restaurants = set()
    else:
        common_restaurants = set.intersection(
            *city_restaurants.values()
        )

    print("\n========== COMMON RESTAURANTS ==========")
    print("Restaurants operating in all cities:")

    for restaurant in sorted(common_restaurants):
        print("-", restaurant)

    print("Total common restaurants:", len(common_restaurants))

    return common_restaurants


# --------------------------------------------------
# 5. COUNTER: FREQUENCY ANALYSIS
# --------------------------------------------------

def frequency_analysis(df):

    issue_counts = Counter(
        df.loc[
            df["Issue_Category"].notna()
            & (df["Issue_Category"] != "No Issue"),
            "Issue_Category"
        ]
    )

    severe_orders = df[
        df["Is_Severely_Late"].astype(str).str.lower().isin(
            ["true", "1"]
        )
    ]

    severe_weather_counts = Counter(
        severe_orders["Weather"].dropna()
    )

    print("\n========== TOP CUSTOMER ISSUES ==========")

    for issue, count in issue_counts.most_common(10):
        print(issue, ":", count)

    print("\n========== SEVERELY LATE ORDERS BY WEATHER ==========")

    for weather, count in severe_weather_counts.most_common():
        print(weather, ":", count)

    return issue_counts, severe_weather_counts


# --------------------------------------------------
# 6. HEAPQ: TOP DELAYED AND EARLIEST ORDERS
# --------------------------------------------------

def delivery_ranking(df, k=5):

    valid_orders = df.dropna(
        subset=["Delivery_Delay_Min"]
    ).to_dict("records")

    most_delayed = heapq.nlargest(
        k,
        valid_orders,
        key=lambda order: order["Delivery_Delay_Min"]
    )

    earliest_orders = heapq.nsmallest(
        k,
        valid_orders,
        key=lambda order: order["Delivery_Delay_Min"]
    )

    print("\n========== TOP 5 MOST DELAYED ORDERS ==========")

    for order in most_delayed:
        print(
            order["Order_ID"],
            "| Delay:",
            order["Delivery_Delay_Min"],
            "minutes"
        )

    print("\n========== TOP 5 EARLIEST ORDERS ==========")

    for order in earliest_orders:
        print(
            order["Order_ID"],
            "| Delay:",
            order["Delivery_Delay_Min"],
            "minutes"
        )

    return most_delayed, earliest_orders


# --------------------------------------------------
# 7. TUPLE + LAMBDA: DELIVERY PARTNER LEADERBOARD
# --------------------------------------------------

def partner_leaderboard(df):

    leaderboard = []

    for partner, group in df.groupby("Delivery_Partner"):

        valid_delay = group["Delivery_Delay_Min"].dropna()

        if valid_delay.empty:
            continue

        average_delay = valid_delay.mean()
        late_rate = (valid_delay > 0).mean() * 100

        leaderboard.append(
            (
                partner,
                round(average_delay, 2),
                round(late_rate, 2)
            )
        )

    leaderboard.sort(
        key=lambda item: (item[1], item[2])
    )

    print("\n========== DELIVERY PARTNER LEADERBOARD ==========")

    for rank, (partner, avg_delay, late_rate) in enumerate(
        leaderboard, start=1
    ):
        print(
            f"{rank}. {partner} | "
            f"Average Delay: {avg_delay} min | "
            f"Late Rate: {late_rate}%"
        )

    return leaderboard


# --------------------------------------------------
# 8. OOP: DELIVERY ORDER CLASS
# --------------------------------------------------

class DeliveryOrder:

    def __init__(self, order_id, city, partner, delay):

        self.order_id = order_id
        self.city = city
        self.partner = partner
        self.delay = delay

    def is_sla_breached(self):
        return self.delay > 10

    def display(self):

        status = (
            "SLA BREACHED"
            if self.is_sla_breached()
            else "WITHIN SLA"
        )

        return (
            f"Order: {self.order_id} | "
            f"City: {self.city} | "
            f"Partner: {self.partner} | "
            f"Delay: {self.delay} min | "
            f"Status: {status}"
        )


# --------------------------------------------------
# 9. DEQUE: FIFO DISPATCH QUEUE SIMULATION
# --------------------------------------------------

def dispatch_simulation(df):

    dispatch_queue = deque()

    ordered_df = df.sort_values(
        "Order_Timestamp",
        kind="stable"
    )

    for row in ordered_df.itertuples(index=False):

        if pd.isna(row.Delivery_Delay_Min):
            continue

        order = DeliveryOrder(
            order_id=row.Order_ID,
            city=row.City,
            partner=row.Delivery_Partner,
            delay=float(row.Delivery_Delay_Min)
        )

        dispatch_queue.append(order)

    total_processed = 0
    sla_breaches = 0

    print("\n========== FIFO DISPATCH SIMULATION ==========")

    while dispatch_queue:

        order = dispatch_queue.popleft()

        total_processed += 1

        if order.is_sla_breached():
            sla_breaches += 1

        # Display only first 5 processed orders
        if total_processed <= 5:
            print(order.display())

    print("\n========== DISPATCH SUMMARY ==========")
    print("Total orders processed:", total_processed)
    print("SLA breaches (>10 min):", sla_breaches)
    print(
        "SLA breach rate:",
        round(sla_breaches / total_processed * 100, 2),
        "%"
    )

    return total_processed, sla_breaches


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\n" + "=" * 55)
    print("FOOD DELIVERY DSA ANALYSIS SYSTEM")
    print("=" * 55)

    df = load_data()

    city_wise_analysis(df)

    common_restaurants_analysis(df)

    frequency_analysis(df)

    delivery_ranking(df)

    partner_leaderboard(df)

    dispatch_simulation(df)

    print("\n" + "=" * 55)
    print("ALL DSA ANALYSES COMPLETED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()
