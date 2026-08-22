import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Supply Chain Control Tower",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS_DIR = (
    BASE_DIR
    / "outputs"
    / "reports"
)

FORECASTS_DIR = (
    BASE_DIR
    / "outputs"
    / "forecasts"
)


# ==================================================
# PAGE TITLE
# ==================================================

st.title("📊 Supply Chain Control Tower")

st.markdown(
    """
    Demand Forecasting • Inventory Optimization •
    Supplier Analytics • Procurement Risk Management
    """
)

st.divider()


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    inventory_df = pd.read_csv(
        REPORTS_DIR
        / "inventory_optimization_report.csv"
    )

    supplier_df = pd.read_csv(
        REPORTS_DIR
        / "supplier_performance_report.csv"
    )

    risk_df = pd.read_csv(
        REPORTS_DIR
        / "procurement_risk_report.csv"
    )

    forecast_df = pd.read_csv(
        FORECASTS_DIR
        / "30_day_demand_forecast.csv"
    )

    return (
        inventory_df,
        supplier_df,
        risk_df,
        forecast_df
    )


try:

    (
        inventory_df,
        supplier_df,
        risk_df,
        forecast_df
    ) = load_data()

except FileNotFoundError:

    st.error(
        """
        Required report files were not found.

        Please run the following scripts first:

        1. python src/demand_forecasting.py
        2. python src/inventory_optimization.py
        3. python src/supplier_analytics.py
        4. python src/procurement_risk.py
        """
    )

    st.stop()


# ==================================================
# SIDEBAR FILTERS
# ==================================================

st.sidebar.header("🔍 Filters")

all_products = sorted(
    inventory_df["Product_Name"]
    .unique()
)

selected_products = st.sidebar.multiselect(
    "Select Products",
    options=all_products,
    default=all_products
)


all_suppliers = sorted(
    risk_df["Supplier"]
    .dropna()
    .unique()
)

selected_suppliers = st.sidebar.multiselect(
    "Select Suppliers",
    options=all_suppliers,
    default=all_suppliers
)


# ==================================================
# APPLY FILTERS
# ==================================================

filtered_inventory = inventory_df[
    inventory_df["Product_Name"]
    .isin(selected_products)
]

filtered_risk = risk_df[
    (
        risk_df["Product_Name"]
        .isin(selected_products)
    )
    &
    (
        risk_df["Supplier"]
        .isin(selected_suppliers)
    )
]

filtered_supplier = supplier_df[
    supplier_df["Supplier"]
    .isin(selected_suppliers)
]

filtered_forecast = forecast_df[
    forecast_df["Product_Name"]
    .isin(selected_products)
]


# ==================================================
# OVERALL KPIs
# ==================================================

st.header("📌 Supply Chain Overview")

total_inventory = (
    filtered_inventory["Current_Inventory"]
    .sum()
)

critical_items = len(
    filtered_risk[
        filtered_risk[
            "Procurement_Priority"
        ]
        == "Critical"
    ]
)

reorder_items = len(
    filtered_inventory[
        filtered_inventory[
            "Inventory_Status"
        ]
        == "Reorder Required"
    ]
)

average_qcds = (
    filtered_supplier["QCDS_Score"]
    .mean()
)


col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Inventory",
        f"{total_inventory:,.0f}"
    )


with col2:

    st.metric(
        "Critical Procurement Items",
        critical_items
    )


with col3:

    st.metric(
        "Reorder Required",
        reorder_items
    )


with col4:

    st.metric(
        "Average Supplier QCDS",
        f"{average_qcds:.1f}"
        if pd.notna(average_qcds)
        else "N/A"
    )


st.divider()


# ==================================================
# PROCUREMENT RISK ALERTS
# ==================================================

st.header("⚠️ Procurement Risk Alerts")

critical_risk = filtered_risk[
    filtered_risk[
        "Procurement_Priority"
    ].isin(
        [
            "Critical",
            "High"
        ]
    )
]


if len(critical_risk) > 0:

    st.dataframe(
        critical_risk[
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
        ],
        use_container_width=True,
        hide_index=True
    )

else:

    st.success(
        "No critical or high procurement risks identified."
    )


st.divider()


# ==================================================
# INVENTORY ANALYTICS
# ==================================================

st.header("📦 Inventory Analytics")

inventory_col1, inventory_col2 = st.columns(2)


with inventory_col1:

    inventory_status_chart = px.bar(
        filtered_inventory,
        x="Product_Name",
        y="Current_Inventory",
        color="Inventory_Status",
        title="Current Inventory by Product",
        text_auto=True
    )

    st.plotly_chart(
        inventory_status_chart,
        use_container_width=True
    )


with inventory_col2:

    inventory_gap_chart = px.bar(
        filtered_inventory,
        x="Product_Name",
        y="Inventory_Gap",
        title="Inventory Gap vs Reorder Point",
        text_auto=".0f"
    )

    st.plotly_chart(
        inventory_gap_chart,
        use_container_width=True
    )


st.subheader("Inventory Optimization Details")

st.dataframe(
    filtered_inventory[
        [
            "Product_ID",
            "Product_Name",
            "Current_Inventory",
            "Safety_Stock",
            "Reorder_Point",
            "EOQ",
            "Inventory_Status",
            "Recommended_Order_Qty"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


st.divider()


# ==================================================
# DEMAND FORECASTING
# ==================================================

st.header("📈 30-Day Demand Forecast")

forecast_df["Date"] = pd.to_datetime(
    forecast_df["Date"]
)


if len(filtered_forecast) > 0:

    forecast_chart = px.line(
        filtered_forecast,
        x="Date",
        y="Forecast_Demand",
        color="Product_Name",
        markers=True,
        title="Predicted Demand for the Next 30 Days"
    )

    st.plotly_chart(
        forecast_chart,
        use_container_width=True
    )


forecast_summary = (
    filtered_forecast
    .groupby("Product_Name")
    ["Forecast_Demand"]
    .sum()
    .reset_index()
)


forecast_summary = (
    forecast_summary
    .rename(
        columns={
            "Forecast_Demand":
            "30-Day Forecast"
        }
    )
)


st.subheader("Forecast Summary")

st.dataframe(
    forecast_summary,
    use_container_width=True,
    hide_index=True
)


st.divider()


# ==================================================
# SUPPLIER PERFORMANCE
# ==================================================

st.header("🚚 Supplier Performance")

supplier_col1, supplier_col2 = st.columns(2)


with supplier_col1:

    qcds_chart = px.bar(
        filtered_supplier,
        x="Supplier",
        y="QCDS_Score",
        color="Supplier_Status",
        title="Supplier QCDS Performance Score",
        text_auto=".2f"
    )

    st.plotly_chart(
        qcds_chart,
        use_container_width=True
    )


with supplier_col2:

    delivery_chart = px.bar(
        filtered_supplier,
        x="Supplier",
        y="On_Time_Delivery_Rate",
        color="Supplier_Status",
        title="On-Time Delivery Rate (%)",
        text_auto=".1f"
    )

    st.plotly_chart(
        delivery_chart,
        use_container_width=True
    )


st.subheader("Supplier Performance Details")

st.dataframe(
    filtered_supplier[
        [
            "Supplier",
            "Total_Transactions",
            "Total_Procurement_Value",
            "Average_Quality_Score",
            "On_Time_Delivery_Rate",
            "Average_Delivery_Delay",
            "QCDS_Score",
            "Supplier_Status",
            "Risk_Flags",
            "Recommended_Alternate"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


st.divider()


# ==================================================
# PROCUREMENT PRIORITY
# ==================================================

st.header("🎯 Procurement Priority Analysis")

priority_chart = px.bar(
    filtered_risk,
    x="Product_Name",
    y="Procurement_Risk_Score",
    color="Procurement_Priority",
    title="Procurement Risk Score by Product",
    text_auto=".2f"
)

st.plotly_chart(
    priority_chart,
    use_container_width=True
)


st.subheader(
    "Recommended Procurement Actions"
)

st.dataframe(
    filtered_risk[
        [
            "Product_Name",
            "Supplier",
            "Inventory_Status",
            "Stockout_Risk",
            "Supplier_Status",
            "Procurement_Risk_Score",
            "Procurement_Priority",
            "Supply_Continuity_Score",
            "Recommended_Action"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Supply Chain Control Tower | "
    "Demand Planning • Inventory Optimization • "
    "Supplier Analytics • Procurement Risk Management"
)