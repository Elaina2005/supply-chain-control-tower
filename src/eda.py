import pandas as pd
import matplotlib.pyplot as plt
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


# ==================================================
# LOAD DATA
# ==================================================

print("=" * 60)
print("SUPPLY CHAIN EXPLORATORY DATA ANALYSIS")
print("=" * 60)

df = pd.read_csv(
    PROCESSED_DATA_FILE
)

df["Date"] = pd.to_datetime(
    df["Date"]
)

print(f"\nRecords loaded: {len(df):,}")
print(f"Products: {df['Product_ID'].nunique()}")
print(f"Suppliers: {df['Supplier'].nunique()}")


# ==================================================
# 1. DEMAND TREND OVER TIME
# ==================================================

print("\nGenerating demand trend analysis...")

monthly_demand = (
    df.groupby(
        pd.Grouper(
            key="Date",
            freq="ME"
        )
    )["Demand"]
    .sum()
)

plt.figure(figsize=(10, 5))

plt.plot(
    monthly_demand.index,
    monthly_demand.values
)

plt.title("Monthly Demand Trend")
plt.xlabel("Month")
plt.ylabel("Total Demand")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_demand_trend.png",
    dpi=300
)

plt.close()


# ==================================================
# 2. DEMAND BY PRODUCT
# ==================================================

print("Generating product demand analysis...")

product_demand = (
    df.groupby("Product_Name")["Demand"]
    .sum()
    .sort_values(
        ascending=False
    )
)

plt.figure(figsize=(10, 5))

plt.bar(
    product_demand.index,
    product_demand.values
)

plt.title("Total Demand by Product")
plt.xlabel("Product")
plt.ylabel("Total Demand")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "demand_by_product.png",
    dpi=300
)

plt.close()


# ==================================================
# 3. INVENTORY ANALYSIS
# ==================================================

print("Generating inventory analysis...")

latest_inventory = (
    df.sort_values("Date")
    .groupby("Product_Name")
    .tail(1)
    .set_index("Product_Name")
    ["Inventory_Level"]
    .sort_values(
        ascending=False
    )
)

plt.figure(figsize=(10, 5))

plt.bar(
    latest_inventory.index,
    latest_inventory.values
)

plt.title("Latest Inventory Level by Product")
plt.xlabel("Product")
plt.ylabel("Inventory Level")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "latest_inventory_by_product.png",
    dpi=300
)

plt.close()


# ==================================================
# 4. DEMAND VALUE ANALYSIS
# ==================================================

print("Generating demand value analysis...")

product_value = (
    df.groupby("Product_Name")
    ["Demand_Value"]
    .sum()
    .sort_values(
        ascending=False
    )
)

plt.figure(figsize=(10, 5))

plt.bar(
    product_value.index,
    product_value.values
)

plt.title("Total Demand Value by Product")
plt.xlabel("Product")
plt.ylabel("Demand Value")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "demand_value_by_product.png",
    dpi=300
)

plt.close()


# ==================================================
# 5. SUPPLIER DISTRIBUTION
# ==================================================

print("Generating supplier distribution analysis...")

supplier_count = (
    df["Supplier"]
    .value_counts()
    .sort_values(
        ascending=False
    )
)

plt.figure(figsize=(8, 5))

plt.bar(
    supplier_count.index,
    supplier_count.values
)

plt.title("Supplier Transaction Distribution")
plt.xlabel("Supplier")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "supplier_distribution.png",
    dpi=300
)

plt.close()


# ==================================================
# 6. DELIVERY DELAY ANALYSIS
# ==================================================

print("Generating delivery delay analysis...")

supplier_delay = (
    df.groupby("Supplier")
    ["Delivery_Delay_Days"]
    .mean()
    .sort_values(
        ascending=False
    )
)

plt.figure(figsize=(8, 5))

plt.bar(
    supplier_delay.index,
    supplier_delay.values
)

plt.title("Average Delivery Delay by Supplier")
plt.xlabel("Supplier")
plt.ylabel("Average Delay (Days)")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "average_delivery_delay.png",
    dpi=300
)

plt.close()


# ==================================================
# SUMMARY STATISTICS
# ==================================================

print("\n" + "=" * 60)
print("SUPPLY CHAIN SUMMARY")
print("=" * 60)

print(
    f"\nTotal Demand: "
    f"{df['Demand'].sum():,}"
)

print(
    f"Average Daily Demand: "
    f"{df['Demand'].mean():.2f}"
)

print(
    f"Average Inventory Level: "
    f"{df['Inventory_Level'].mean():.2f}"
)

print(
    f"Total Demand Value: "
    f"{df['Demand_Value'].sum():,.2f}"
)

print(
    f"Average Delivery Delay: "
    f"{df['Delivery_Delay_Days'].mean():.2f} days"
)

print(
    f"On-Time Delivery Rate: "
    f"{df['On_Time_Delivery'].mean() * 100:.2f}%"
)


# ==================================================
# COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"\nCharts saved to:\n{OUTPUT_DIR}")