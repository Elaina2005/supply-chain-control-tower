import pandas as pd
from pathlib import Path


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "supply_chain_data.csv"
)

PROCESSED_DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed"
)

PROCESSED_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    PROCESSED_DATA_DIR
    / "clean_supply_chain_data.csv"
)


# ==================================================
# LOAD DATA
# ==================================================

print("=" * 60)
print("SUPPLY CHAIN DATA PREPROCESSING")
print("=" * 60)

print("\nLoading raw dataset...")

df = pd.read_csv(RAW_DATA_FILE)

print(f"Records loaded: {len(df):,}")
print(f"Columns loaded: {len(df.columns)}")


# ==================================================
# INITIAL DATA QUALITY CHECKS
# ==================================================

print("\n" + "=" * 60)
print("INITIAL DATA QUALITY CHECKS")
print("=" * 60)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())


# ==================================================
# REMOVE DUPLICATES
# ==================================================

duplicates_before = df.duplicated().sum()

if duplicates_before > 0:
    df = df.drop_duplicates()

print(
    f"\nDuplicate records removed: "
    f"{duplicates_before}"
)


# ==================================================
# CONVERT DATE COLUMNS
# ==================================================

date_columns = [
    "Date",
    "Expected_Delivery",
    "Actual_Delivery"
]

for column in date_columns:

    df[column] = pd.to_datetime(
        df[column],
        errors="coerce"
    )


# ==================================================
# HANDLE MISSING VALUES
# ==================================================

print("\nMissing values after date conversion:")
print(df.isnull().sum())

# Remove rows where essential values are missing
essential_columns = [
    "Date",
    "Product_ID",
    "Demand",
    "Inventory_Level",
    "Supplier"
]

rows_before = len(df)

df = df.dropna(
    subset=essential_columns
)

rows_removed = rows_before - len(df)

print(
    f"\nRows removed due to missing "
    f"essential values: {rows_removed}"
)


# ==================================================
# VALIDATE NUMERIC VALUES
# ==================================================

# Demand cannot be negative
df["Demand"] = df["Demand"].clip(lower=0)

# Inventory cannot be negative
df["Inventory_Level"] = (
    df["Inventory_Level"].clip(lower=0)
)

# Lead time should be positive
df["Lead_Time_Days"] = (
    df["Lead_Time_Days"].clip(lower=1)
)

# Unit cost should be positive
df["Unit_Cost"] = (
    df["Unit_Cost"].clip(lower=0)
)

# Quality score should remain between 0 and 100
df["Quality_Score"] = (
    df["Quality_Score"]
    .clip(lower=0, upper=100)
)


# ==================================================
# CREATE DERIVED FEATURES
# ==================================================

print("\nCreating derived features...")


# Day of week
df["Day_of_Week"] = (
    df["Date"].dt.day_name()
)

# Month number
df["Month"] = df["Date"].dt.month

# Month name
df["Month_Name"] = (
    df["Date"].dt.month_name()
)

# Year
df["Year"] = df["Date"].dt.year


# Total procurement/spend value
df["Demand_Value"] = (
    df["Demand"]
    * df["Unit_Cost"]
)


# Delivery delay in days
df["Delivery_Delay_Days"] = (
    df["Actual_Delivery"]
    - df["Expected_Delivery"]
).dt.days


# On-time delivery indicator
df["On_Time_Delivery"] = (
    df["Actual_Delivery"]
    <= df["Expected_Delivery"]
)


# ==================================================
# SORT DATA
# ==================================================

df = df.sort_values(
    by=["Product_ID", "Date"]
).reset_index(drop=True)


# ==================================================
# FINAL DATA QUALITY CHECK
# ==================================================

print("\n" + "=" * 60)
print("FINAL DATA QUALITY CHECK")
print("=" * 60)

print(f"\nFinal Records: {len(df):,}")

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Preview:")
print(df.head())


# ==================================================
# SAVE CLEAN DATA
# ==================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"\nClean dataset saved to:")
print(OUTPUT_FILE)

print(f"\nFinal dataset shape: {df.shape}")