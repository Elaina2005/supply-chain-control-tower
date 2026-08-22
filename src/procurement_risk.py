import pandas as pd
from pathlib import Path


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INVENTORY_FILE = (
    BASE_DIR
    / "outputs"
    / "reports"
    / "inventory_optimization_report.csv"
)

SUPPLIER_FILE = (
    BASE_DIR
    / "outputs"
    / "reports"
    / "supplier_performance_report.csv"
)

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
    / "procurement_risk_report.csv"
)


# ==================================================
# LOAD DATA
# ==================================================

print("=" * 70)
print("PROCUREMENT RISK & SUPPLY CONTINUITY ENGINE")
print("=" * 70)

inventory_df = pd.read_csv(INVENTORY_FILE)

supplier_df = pd.read_csv(SUPPLIER_FILE)

df = pd.read_csv(PROCESSED_DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

print(f"\nInventory records loaded: {len(inventory_df)}")
print(f"Supplier records loaded: {len(supplier_df)}")
print(f"Supply chain records loaded: {len(df):,}")


# ==================================================
# GET PRIMARY SUPPLIER FOR EACH PRODUCT
# ==================================================

product_supplier = (
    df.groupby(
        [
            "Product_ID",
            "Product_Name",
            "Supplier"
        ]
    )
    .size()
    .reset_index(
        name="Transaction_Count"
    )
)

product_supplier = (
    product_supplier
    .sort_values(
        [
            "Product_ID",
            "Transaction_Count"
        ],
        ascending=[
            True,
            False
        ]
    )
    .groupby(
        [
            "Product_ID",
            "Product_Name"
        ]
    )
    .head(1)
)

product_supplier = product_supplier[
    [
        "Product_ID",
        "Product_Name",
        "Supplier"
    ]
]


# ==================================================
# MERGE INVENTORY WITH PRIMARY SUPPLIER
# ==================================================

risk_df = inventory_df.merge(
    product_supplier,
    on=[
        "Product_ID",
        "Product_Name"
    ],
    how="left"
)


# ==================================================
# ADD SUPPLIER PERFORMANCE
# ==================================================

# Rename supplier lead time to avoid conflict with
# Average_Lead_Time already present in inventory_df.

supplier_metrics = supplier_df[
    [
        "Supplier",
        "QCDS_Score",
        "Supplier_Status",
        "Risk_Flags",
        "Recommended_Alternate",
        "On_Time_Delivery_Rate",
        "Average_Lead_Time"
    ]
].copy()

supplier_metrics = supplier_metrics.rename(
    columns={
        "Average_Lead_Time":
        "Supplier_Average_Lead_Time"
    }
)


risk_df = risk_df.merge(
    supplier_metrics,
    on="Supplier",
    how="left"
)


# ==================================================
# HANDLE MISSING VALUES
# ==================================================

# Product-level lead time comes from the inventory report.
# If unavailable, use the supplier-level average lead time.

risk_df["Average_Lead_Time"] = (
    risk_df["Average_Lead_Time"]
    .fillna(
        risk_df["Supplier_Average_Lead_Time"]
    )
)


# ==================================================
# DAYS OF INVENTORY COVER
# ==================================================

risk_df["Days_of_Inventory_Cover"] = (
    risk_df["Current_Inventory"]
    /
    risk_df["Average_Daily_Demand"]
)

# Avoid infinity caused by zero demand
risk_df["Days_of_Inventory_Cover"] = (
    risk_df["Days_of_Inventory_Cover"]
    .replace(
        [float("inf"), float("-inf")],
        0
    )
    .fillna(0)
)


# ==================================================
# STOCKOUT RISK
# ==================================================

def classify_stockout_risk(row):

    if (
        row["Current_Inventory"]
        <= row["Safety_Stock"]
    ):
        return "Critical"

    elif (
        row["Days_of_Inventory_Cover"]
        <= row["Average_Lead_Time"]
    ):
        return "High"

    elif (
        row["Current_Inventory"]
        <= row["Reorder_Point"]
    ):
        return "Medium"

    else:
        return "Low"


risk_df["Stockout_Risk"] = (
    risk_df.apply(
        classify_stockout_risk,
        axis=1
    )
)


# ==================================================
# SUPPLIER RISK SCORE
# ==================================================

def supplier_risk_score(status):

    if status == "High Risk":
        return 4

    elif status == "Watchlist":
        return 3

    elif status == "Approved":
        return 2

    elif status == "Preferred":
        return 1

    return 2


risk_df["Supplier_Risk_Score"] = (
    risk_df["Supplier_Status"]
    .apply(
        supplier_risk_score
    )
)


# ==================================================
# INVENTORY RISK SCORE
# ==================================================

def inventory_risk_score(status):

    if status == "Critical":
        return 4

    elif status == "Reorder Required":
        return 3

    elif status == "Healthy":
        return 1

    elif status == "Excess Inventory":
        return 1

    return 2


risk_df["Inventory_Risk_Score"] = (
    risk_df["Inventory_Status"]
    .apply(
        inventory_risk_score
    )
)


# ==================================================
# STOCKOUT RISK SCORE
# ==================================================

def stockout_risk_score(risk):

    if risk == "Critical":
        return 4

    elif risk == "High":
        return 3

    elif risk == "Medium":
        return 2

    elif risk == "Low":
        return 1

    return 2


risk_df["Stockout_Risk_Score"] = (
    risk_df["Stockout_Risk"]
    .apply(
        stockout_risk_score
    )
)


# ==================================================
# OVERALL PROCUREMENT RISK SCORE
# ==================================================

risk_df["Procurement_Risk_Score"] = (

    risk_df["Inventory_Risk_Score"]
    * 0.40

    +

    risk_df["Stockout_Risk_Score"]
    * 0.35

    +

    risk_df["Supplier_Risk_Score"]
    * 0.25
)


# ==================================================
# PROCUREMENT PRIORITY
# ==================================================

def classify_priority(score):

    if score >= 3.25:
        return "Critical"

    elif score >= 2.50:
        return "High"

    elif score >= 1.75:
        return "Medium"

    else:
        return "Low"


risk_df["Procurement_Priority"] = (
    risk_df["Procurement_Risk_Score"]
    .apply(
        classify_priority
    )
)


# ==================================================
# RECOMMENDED PROCUREMENT ACTION
# ==================================================

def recommend_action(row):

    if row["Procurement_Priority"] == "Critical":

        if row["Supplier_Status"] in [
            "High Risk",
            "Watchlist"
        ]:

            return (
                "Expedite procurement and activate "
                "alternate supplier"
            )

        return "Expedite Purchase Order"

    elif row["Procurement_Priority"] == "High":

        if row["Inventory_Status"] == "Reorder Required":

            return (
                "Create Purchase Requisition and "
                "initiate procurement"
            )

        return (
            "Monitor supplier and expedite delivery"
        )

    elif row["Procurement_Priority"] == "Medium":

        if row["Inventory_Status"] == "Excess Inventory":

            return (
                "Avoid new procurement and consume "
                "existing inventory"
            )

        return (
            "Monitor inventory and review "
            "reorder requirement"
        )

    else:

        if row["Inventory_Status"] == "Excess Inventory":

            return (
                "Hold procurement and optimize "
                "excess inventory"
            )

        return "No immediate procurement action"


risk_df["Recommended_Action"] = (
    risk_df.apply(
        recommend_action,
        axis=1
    )
)


# ==================================================
# SUPPLY CONTINUITY SCORE
# ==================================================

risk_df["Supply_Continuity_Score"] = (

    100

    -

    (
        risk_df["Procurement_Risk_Score"]
        / 4
        * 100
    )
)

risk_df["Supply_Continuity_Score"] = (
    risk_df["Supply_Continuity_Score"]
    .clip(
        lower=0,
        upper=100
    )
)


# ==================================================
# ROUND VALUES
# ==================================================

numeric_columns = [

    "Average_Daily_Demand",

    "Average_Lead_Time",

    "Supplier_Average_Lead_Time",

    "Days_of_Inventory_Cover",

    "QCDS_Score",

    "On_Time_Delivery_Rate",

    "Procurement_Risk_Score",

    "Supply_Continuity_Score"
]

# Only round columns that actually exist
numeric_columns = [
    column
    for column in numeric_columns
    if column in risk_df.columns
]

risk_df[numeric_columns] = (
    risk_df[numeric_columns]
    .round(2)
)


# ==================================================
# SORT BY PROCUREMENT PRIORITY
# ==================================================

priority_order = {

    "Critical": 1,

    "High": 2,

    "Medium": 3,

    "Low": 4
}


risk_df["Priority_Order"] = (
    risk_df["Procurement_Priority"]
    .map(
        priority_order
    )
)


risk_df = risk_df.sort_values(
    by=[
        "Priority_Order",
        "Procurement_Risk_Score"
    ],
    ascending=[
        True,
        False
    ]
)


risk_df = risk_df.drop(
    columns="Priority_Order"
)


# ==================================================
# SAVE REPORT
# ==================================================

risk_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# DISPLAY PROCUREMENT SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("PROCUREMENT RISK SUMMARY")
print("=" * 70)


print(
    risk_df[
        [
            "Product_Name",
            "Supplier",
            "Current_Inventory",
            "Days_of_Inventory_Cover",
            "Stockout_Risk",
            "Supplier_Status",
            "Procurement_Priority",
            "Recommended_Action"
        ]
    ].to_string(
        index=False
    )
)


# ==================================================
# PRIORITY SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("PROCUREMENT PRIORITY SUMMARY")
print("=" * 70)


print(
    risk_df[
        "Procurement_Priority"
    ].value_counts()
)


# ==================================================
# CRITICAL PROCUREMENT ITEMS
# ==================================================

critical_items = risk_df[
    risk_df[
        "Procurement_Priority"
    ]
    == "Critical"
]


print("\n" + "=" * 70)
print("CRITICAL PROCUREMENT ITEMS")
print("=" * 70)


if len(critical_items) > 0:

    print(
        critical_items[
            [
                "Product_Name",
                "Supplier",
                "Inventory_Status",
                "Stockout_Risk",
                "Supplier_Status",
                "Recommended_Action"
            ]
        ].to_string(
            index=False
        )
    )

else:

    print(
        "No critical procurement "
        "items identified."
    )


# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("PROCUREMENT RISK ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nReport saved to:\n{OUTPUT_FILE}"
)