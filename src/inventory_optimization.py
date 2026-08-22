import pandas as pd
import numpy as np

from pathlib import Path


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "clean_supply_chain_data.csv"
)

FORECAST_FILE = (
    BASE_DIR
    / "outputs"
    / "forecasts"
    / "30_day_demand_forecast.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "reports"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "inventory_optimization_report.csv"
)


# ==================================================
# LOAD DATA
# ==================================================

print("=" * 70)
print("SUPPLY CHAIN INVENTORY OPTIMIZATION")
print("=" * 70)

df = pd.read_csv(PROCESSED_DATA_FILE)

forecast_df = pd.read_csv(FORECAST_FILE)

df["Date"] = pd.to_datetime(df["Date"])

print(f"\nHistorical records loaded: {len(df):,}")
print(f"Forecast records loaded: {len(forecast_df):,}")


# ==================================================
# DEMAND STATISTICS BY PRODUCT
# ==================================================

demand_stats = (
    df.groupby(
        ["Product_ID", "Product_Name"]
    )["Demand"]
    .agg(
        Average_Daily_Demand="mean",
        Demand_Std_Dev="std"
    )
    .reset_index()
)


# ==================================================
# AVERAGE LEAD TIME BY PRODUCT
# ==================================================

lead_time_stats = (
    df.groupby(
        ["Product_ID", "Product_Name"]
    )["Lead_Time_Days"]
    .mean()
    .reset_index(
        name="Average_Lead_Time"
    )
)


# ==================================================
# CURRENT INVENTORY
# ==================================================

latest_inventory = (
    df.sort_values("Date")
    .groupby(
        ["Product_ID", "Product_Name"]
    )
    .tail(1)
    [
        [
            "Product_ID",
            "Product_Name",
            "Inventory_Level"
        ]
    ]
    .rename(
        columns={
            "Inventory_Level":
            "Current_Inventory"
        }
    )
)


# ==================================================
# FORECAST DEMAND SUMMARY
# ==================================================

forecast_summary = (
    forecast_df.groupby(
        ["Product_ID", "Product_Name"]
    )["Forecast_Demand"]
    .sum()
    .reset_index(
        name="Forecast_30_Day_Demand"
    )
)


# ==================================================
# MERGE ALL INVENTORY DATA
# ==================================================

inventory_df = demand_stats.merge(
    lead_time_stats,
    on=[
        "Product_ID",
        "Product_Name"
    ]
)

inventory_df = inventory_df.merge(
    latest_inventory,
    on=[
        "Product_ID",
        "Product_Name"
    ]
)

inventory_df = inventory_df.merge(
    forecast_summary,
    on=[
        "Product_ID",
        "Product_Name"
    ]
)


# ==================================================
# HANDLE MISSING VALUES
# ==================================================

inventory_df["Demand_Std_Dev"] = (
    inventory_df["Demand_Std_Dev"]
    .fillna(0)
)


# ==================================================
# SAFETY STOCK CALCULATION
# ==================================================

# Service level: 95%
Z_SCORE = 1.65

inventory_df["Safety_Stock"] = (
    Z_SCORE
    * inventory_df["Demand_Std_Dev"]
    * np.sqrt(
        inventory_df["Average_Lead_Time"]
    )
)


# ==================================================
# REORDER POINT (ROP)
# ==================================================

inventory_df["Reorder_Point"] = (
    (
        inventory_df["Average_Daily_Demand"]
        * inventory_df["Average_Lead_Time"]
    )
    + inventory_df["Safety_Stock"]
)


# ==================================================
# ANNUAL DEMAND
# ==================================================

inventory_df["Annual_Demand"] = (
    inventory_df["Average_Daily_Demand"]
    * 365
)


# ==================================================
# EOQ CALCULATION
# ==================================================

# Assumed ordering cost per order
ORDERING_COST = 1000

# Holding cost = 20% of average unit cost
unit_cost = (
    df.groupby(
        ["Product_ID", "Product_Name"]
    )["Unit_Cost"]
    .mean()
    .reset_index(
        name="Average_Unit_Cost"
    )
)

inventory_df = inventory_df.merge(
    unit_cost,
    on=[
        "Product_ID",
        "Product_Name"
    ]
)

inventory_df["Holding_Cost"] = (
    inventory_df["Average_Unit_Cost"]
    * 0.20
)


# EOQ = sqrt((2 * D * S) / H)

inventory_df["EOQ"] = np.sqrt(
    (
        2
        * inventory_df["Annual_Demand"]
        * ORDERING_COST
    )
    /
    inventory_df["Holding_Cost"]
)


# ==================================================
# INVENTORY GAP
# ==================================================

inventory_df["Inventory_Gap"] = (
    inventory_df["Current_Inventory"]
    - inventory_df["Reorder_Point"]
)


# ==================================================
# INVENTORY STATUS
# ==================================================

def classify_inventory(row):

    if row["Current_Inventory"] <= row["Safety_Stock"]:
        return "Critical"

    elif row["Current_Inventory"] <= row["Reorder_Point"]:
        return "Reorder Required"

    elif (
        row["Current_Inventory"]
        > row["Reorder_Point"]
        * 2
    ):
        return "Excess Inventory"

    else:
        return "Healthy"


inventory_df["Inventory_Status"] = (
    inventory_df.apply(
        classify_inventory,
        axis=1
    )
)


# ==================================================
# RECOMMENDED ORDER QUANTITY
# ==================================================

def calculate_order_quantity(row):

    if row["Inventory_Status"] in [
        "Critical",
        "Reorder Required"
    ]:

        # Order at least enough to reach
        # EOQ level after covering the gap
        required_quantity = (
            row["Reorder_Point"]
            - row["Current_Inventory"]
        )

        return max(
            round(row["EOQ"]),
            round(required_quantity)
        )

    return 0


inventory_df["Recommended_Order_Qty"] = (
    inventory_df.apply(
        calculate_order_quantity,
        axis=1
    )
)


# ==================================================
# ROUND NUMERIC COLUMNS
# ==================================================

numeric_columns = [
    "Average_Daily_Demand",
    "Demand_Std_Dev",
    "Average_Lead_Time",
    "Forecast_30_Day_Demand",
    "Safety_Stock",
    "Reorder_Point",
    "Annual_Demand",
    "Average_Unit_Cost",
    "Holding_Cost",
    "EOQ",
    "Inventory_Gap"
]

inventory_df[numeric_columns] = (
    inventory_df[numeric_columns]
    .round(2)
)


# ==================================================
# SORT BY RISK
# ==================================================

status_order = {
    "Critical": 1,
    "Reorder Required": 2,
    "Healthy": 3,
    "Excess Inventory": 4
}

inventory_df["Risk_Priority"] = (
    inventory_df["Inventory_Status"]
    .map(status_order)
)

inventory_df = inventory_df.sort_values(
    by="Risk_Priority"
)

inventory_df = inventory_df.drop(
    columns="Risk_Priority"
)


# ==================================================
# SAVE REPORT
# ==================================================

inventory_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 70)
print("INVENTORY OPTIMIZATION SUMMARY")
print("=" * 70)

print(
    inventory_df[
        [
            "Product_Name",
            "Current_Inventory",
            "Safety_Stock",
            "Reorder_Point",
            "EOQ",
            "Inventory_Status",
            "Recommended_Order_Qty"
        ]
    ].to_string(
        index=False
    )
)


print("\n" + "=" * 70)
print("INVENTORY STATUS SUMMARY")
print("=" * 70)

print(
    inventory_df[
        "Inventory_Status"
    ].value_counts()
)


print("\n" + "=" * 70)
print("INVENTORY OPTIMIZATION COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nReport saved to:\n{OUTPUT_FILE}"
)