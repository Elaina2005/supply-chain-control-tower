import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# REPRODUCIBILITY
# ==================================================

np.random.seed(42)


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"

# Create the folder if it does not exist
RAW_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# PRODUCT MASTER DATA
# ==================================================

products = [
    {
        "product_id": "P001",
        "product_name": "Bearing",
        "category": "Mechanical",
        "base_demand": 50,
        "base_cost": 500
    },
    {
        "product_id": "P002",
        "product_name": "Motor",
        "category": "Electrical",
        "base_demand": 20,
        "base_cost": 5000
    },
    {
        "product_id": "P003",
        "product_name": "Conveyor Belt",
        "category": "Mechanical",
        "base_demand": 35,
        "base_cost": 1200
    },
    {
        "product_id": "P004",
        "product_name": "Hydraulic Pump",
        "category": "Hydraulic",
        "base_demand": 15,
        "base_cost": 8000
    },
    {
        "product_id": "P005",
        "product_name": "Gearbox",
        "category": "Mechanical",
        "base_demand": 10,
        "base_cost": 10000
    },
    {
        "product_id": "P006",
        "product_name": "Steel Plate",
        "category": "Raw Material",
        "base_demand": 100,
        "base_cost": 300
    },
    {
        "product_id": "P007",
        "product_name": "Control Panel",
        "category": "Electrical",
        "base_demand": 12,
        "base_cost": 15000
    },
    {
        "product_id": "P008",
        "product_name": "Temperature Sensor",
        "category": "Electronics",
        "base_demand": 60,
        "base_cost": 800
    }
]


# ==================================================
# SUPPLIER MASTER DATA
# ==================================================

suppliers = [
    "Supplier A",
    "Supplier B",
    "Supplier C",
    "Supplier D"
]


# ==================================================
# DATE RANGE
# ==================================================

dates = pd.date_range(
    start="2024-01-01",
    end="2025-12-31",
    freq="D"
)


# ==================================================
# GENERATE SYNTHETIC SUPPLY CHAIN DATA
# ==================================================

records = []

for product in products:

    # Initial inventory for each product
    inventory = np.random.randint(300, 1000)

    for date in dates:

        # ------------------------------------------
        # DEMAND GENERATION
        # ------------------------------------------

        # Seasonal demand pattern
        seasonal_effect = (
            0.20
            * product["base_demand"]
            * np.sin(
                2
                * np.pi
                * date.dayofyear
                / 365
            )
        )

        # Small increasing demand trend
        trend = (
            (date - dates[0]).days
            * 0.01
        )

        # Random variation
        noise = np.random.normal(
            0,
            product["base_demand"] * 0.15
        )

        # Final demand
        demand = max(
            1,
            round(
                product["base_demand"]
                + seasonal_effect
                + trend
                + noise
            )
        )

        # ------------------------------------------
        # SUPPLIER ASSIGNMENT
        # ------------------------------------------

        supplier = np.random.choice(suppliers)

        # ------------------------------------------
        # LEAD TIME
        # ------------------------------------------

        lead_time = np.random.randint(
            3,
            15
        )

        # ------------------------------------------
        # UNIT COST
        # ------------------------------------------

        unit_cost = round(
            product["base_cost"]
            * np.random.uniform(0.9, 1.1),
            2
        )

        # ------------------------------------------
        # INVENTORY UPDATE
        # ------------------------------------------

        inventory = inventory - demand

        # Replenish inventory when it becomes low
        if inventory < 150:

            replenishment = np.random.randint(
                400,
                1000
            )

            inventory += replenishment

        # Ensure inventory never becomes negative
        inventory = max(
            inventory,
            0
        )

        # ------------------------------------------
        # DELIVERY INFORMATION
        # ------------------------------------------

        expected_delivery = (
            date
            + pd.Timedelta(days=lead_time)
        )

        # Delivery can be early, on-time, or delayed
        delivery_delay = np.random.randint(
            -2,
            6
        )

        actual_delivery = (
            expected_delivery
            + pd.Timedelta(days=delivery_delay)
        )

        # ------------------------------------------
        # QUALITY SCORE
        # ------------------------------------------

        quality_score = round(
            np.random.uniform(80, 100),
            2
        )

        # ------------------------------------------
        # STORE RECORD
        # ------------------------------------------

        records.append({
            "Date": date,
            "Product_ID": product["product_id"],
            "Product_Name": product["product_name"],
            "Category": product["category"],
            "Demand": demand,
            "Inventory_Level": inventory,
            "Supplier": supplier,
            "Lead_Time_Days": lead_time,
            "Unit_Cost": unit_cost,
            "Expected_Delivery": expected_delivery,
            "Actual_Delivery": actual_delivery,
            "Quality_Score": quality_score
        })


# ==================================================
# CREATE DATAFRAME
# ==================================================

df = pd.DataFrame(records)


# ==================================================
# SORT DATA
# ==================================================

df = df.sort_values(
    by=["Product_ID", "Date"]
).reset_index(drop=True)


# ==================================================
# SAVE DATASET
# ==================================================

output_file = (
    RAW_DATA_DIR
    / "supply_chain_data.csv"
)

df.to_csv(
    output_file,
    index=False
)


# ==================================================
# DISPLAY RESULTS
# ==================================================

print("=" * 60)
print("SUPPLY CHAIN DATASET GENERATED SUCCESSFULLY")
print("=" * 60)

print(f"\nSaved to:\n{output_file}")

print(f"\nTotal Records: {len(df):,}")
print(f"Total Products: {df['Product_ID'].nunique()}")
print(f"Total Suppliers: {df['Supplier'].nunique()}")

print("\nDataset Preview:")
print(df.head())

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nDemand Summary:")
print(df["Demand"].describe())