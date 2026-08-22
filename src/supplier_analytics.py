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
    / "supplier_performance_report.csv"
)


# ==================================================
# LOAD DATA
# ==================================================

print("=" * 70)
print("SUPPLIER PERFORMANCE & PROCUREMENT ANALYTICS")
print("=" * 70)

df = pd.read_csv(PROCESSED_DATA_FILE)

df["Date"] = pd.to_datetime(
    df["Date"]
)

print(f"\nRecords loaded: {len(df):,}")
print(f"Suppliers found: {df['Supplier'].nunique()}")


# ==================================================
# PREPARE PROCUREMENT VALUE
# ==================================================

# If Demand_Value already exists, use it.
# Otherwise calculate procurement value.
if "Demand_Value" not in df.columns:

    df["Demand_Value"] = (
        df["Demand"]
        * df["Unit_Cost"]
    )


# ==================================================
# SUPPLIER PERFORMANCE METRICS
# ==================================================

supplier_df = (
    df.groupby("Supplier")
    .agg(
        Total_Transactions=(
            "Supplier",
            "count"
        ),

        Total_Procurement_Value=(
            "Demand_Value",
            "sum"
        ),

        Average_Quality_Score=(
            "Quality_Score",
            "mean"
        ),

        Average_Delivery_Delay=(
            "Delivery_Delay_Days",
            "mean"
        ),

        On_Time_Delivery_Rate=(
            "On_Time_Delivery",
            "mean"
        ),

        Average_Lead_Time=(
            "Lead_Time_Days",
            "mean"
        )
    )
    .reset_index()
)


# ==================================================
# CONVERT ON-TIME DELIVERY TO PERCENTAGE
# ==================================================

supplier_df["On_Time_Delivery_Rate"] = (
    supplier_df["On_Time_Delivery_Rate"]
    * 100
)


# ==================================================
# QUALITY SCORE
# ==================================================

# Quality score is already between 0 and 100
supplier_df["Quality_Performance"] = (
    supplier_df["Average_Quality_Score"]
)


# ==================================================
# DELIVERY SCORE
# ==================================================

# Higher OTD = better score
supplier_df["Delivery_Performance"] = (
    supplier_df["On_Time_Delivery_Rate"]
)


# ==================================================
# COST / PROCUREMENT SCORE
# ==================================================

# Compare suppliers based on their average unit cost.
# Lower cost receives a better score.

supplier_cost = (
    df.groupby("Supplier")
    ["Unit_Cost"]
    .mean()
    .reset_index(
        name="Average_Unit_Cost"
    )
)

supplier_df = supplier_df.merge(
    supplier_cost,
    on="Supplier",
    how="left"
)


min_cost = (
    supplier_df["Average_Unit_Cost"]
    .min()
)

max_cost = (
    supplier_df["Average_Unit_Cost"]
    .max()
)


if max_cost != min_cost:

    supplier_df["Cost_Performance"] = (
        (
            max_cost
            - supplier_df["Average_Unit_Cost"]
        )
        /
        (
            max_cost
            - min_cost
        )
        * 100
    )

else:

    supplier_df["Cost_Performance"] = 100


# ==================================================
# SERVICE SCORE
# ==================================================

# Lower delivery delay means better service.

min_delay = (
    supplier_df["Average_Delivery_Delay"]
    .min()
)

max_delay = (
    supplier_df["Average_Delivery_Delay"]
    .max()
)


if max_delay != min_delay:

    supplier_df["Service_Performance"] = (
        (
            max_delay
            - supplier_df["Average_Delivery_Delay"]
        )
        /
        (
            max_delay
            - min_delay
        )
        * 100
    )

else:

    supplier_df["Service_Performance"] = 100


# ==================================================
# QCDS PERFORMANCE SCORE
# ==================================================

# Q = Quality       -> 30%
# C = Cost          -> 25%
# D = Delivery      -> 30%
# S = Service       -> 15%

supplier_df["QCDS_Score"] = (

    supplier_df["Quality_Performance"]
    * 0.30

    +

    supplier_df["Cost_Performance"]
    * 0.25

    +

    supplier_df["Delivery_Performance"]
    * 0.30

    +

    supplier_df["Service_Performance"]
    * 0.15
)


# ==================================================
# SUPPLIER RISK CLASSIFICATION
# ==================================================

def classify_supplier(score):

    if score >= 80:
        return "Preferred"

    elif score >= 65:
        return "Approved"

    elif score >= 50:
        return "Watchlist"

    else:
        return "High Risk"


supplier_df["Supplier_Status"] = (
    supplier_df["QCDS_Score"]
    .apply(classify_supplier)
)


# ==================================================
# SUPPLIER RISK FLAGS
# ==================================================

def identify_risk(row):

    risks = []

    if row["On_Time_Delivery_Rate"] < 80:
        risks.append("Low OTD")

    if row["Average_Quality_Score"] < 80:
        risks.append("Quality Risk")

    if row["Average_Delivery_Delay"] > 3:
        risks.append("Delivery Delay")

    if not risks:
        return "No Major Risk"

    return ", ".join(risks)


supplier_df["Risk_Flags"] = (
    supplier_df.apply(
        identify_risk,
        axis=1
    )
)


# ==================================================
# ALTERNATE SUPPLIER RECOMMENDATION
# ==================================================

# Rank suppliers by QCDS score.

supplier_df = supplier_df.sort_values(
    by="QCDS_Score",
    ascending=False
).reset_index(
    drop=True
)


def recommend_alternate(row, ranked_suppliers):

    # Preferred suppliers do not need
    # an alternate recommendation.

    if row["Supplier_Status"] == "Preferred":
        return "Not Required"

    # Find the highest-ranked supplier
    # different from the current supplier.

    for supplier in ranked_suppliers:

        if supplier != row["Supplier"]:
            return supplier

    return "No Alternate Available"


ranked_suppliers = (
    supplier_df["Supplier"]
    .tolist()
)


supplier_df["Recommended_Alternate"] = (
    supplier_df.apply(
        lambda row: recommend_alternate(
            row,
            ranked_suppliers
        ),
        axis=1
    )
)


# ==================================================
# ROUND NUMERIC COLUMNS
# ==================================================

numeric_columns = [

    "Total_Procurement_Value",

    "Average_Quality_Score",

    "Average_Delivery_Delay",

    "On_Time_Delivery_Rate",

    "Average_Lead_Time",

    "Average_Unit_Cost",

    "Quality_Performance",

    "Cost_Performance",

    "Delivery_Performance",

    "Service_Performance",

    "QCDS_Score"
]


supplier_df[numeric_columns] = (
    supplier_df[numeric_columns]
    .round(2)
)


# ==================================================
# SAVE REPORT
# ==================================================

supplier_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# DISPLAY SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("SUPPLIER PERFORMANCE SUMMARY")
print("=" * 70)

print(
    supplier_df[
        [
            "Supplier",
            "On_Time_Delivery_Rate",
            "Average_Quality_Score",
            "Average_Delivery_Delay",
            "QCDS_Score",
            "Supplier_Status",
            "Risk_Flags",
            "Recommended_Alternate"
        ]
    ].to_string(
        index=False
    )
)


print("\n" + "=" * 70)
print("SUPPLIER STATUS SUMMARY")
print("=" * 70)

print(
    supplier_df[
        "Supplier_Status"
    ].value_counts()
)


print("\n" + "=" * 70)
print("PROCUREMENT SUMMARY")
print("=" * 70)

print(
    f"Total Procurement Value: "
    f"{supplier_df['Total_Procurement_Value'].sum():,.2f}"
)

print(
    f"Average QCDS Score: "
    f"{supplier_df['QCDS_Score'].mean():.2f}"
)

print(
    f"Best Performing Supplier: "
    f"{supplier_df.iloc[0]['Supplier']}"
)

print(
    f"Best QCDS Score: "
    f"{supplier_df.iloc[0]['QCDS_Score']:.2f}"
)


print("\n" + "=" * 70)
print("SUPPLIER ANALYTICS COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nReport saved to:\n{OUTPUT_FILE}"
)