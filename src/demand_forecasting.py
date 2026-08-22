import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error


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

FORECAST_OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "forecasts"
)

FORECAST_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# LOAD DATA
# ==================================================

print("=" * 70)
print("SUPPLY CHAIN DEMAND FORECASTING")
print("=" * 70)

df = pd.read_csv(PROCESSED_DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

print(f"\nRecords loaded: {len(df):,}")
print(f"Products found: {df['Product_ID'].nunique()}")


# ==================================================
# FORECASTING METRICS
# ==================================================

def calculate_metrics(actual, predicted):
    """
    Calculate MAE, RMSE, and MAPE.
    """

    actual = np.array(actual)
    predicted = np.array(predicted)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    # Avoid division by zero
    mask = actual != 0

    if mask.sum() > 0:
        mape = np.mean(
            np.abs(
                (
                    actual[mask]
                    - predicted[mask]
                )
                / actual[mask]
            )
        ) * 100
    else:
        mape = 0

    return mae, rmse, mape


# ==================================================
# MOVING AVERAGE FORECAST
# ==================================================

def moving_average_forecast(
    train,
    test,
    window=7
):
    """
    Forecast test values using a rolling
    moving average.
    """

    history = list(train)
    predictions = []

    for i in range(len(test)):

        # Calculate average of the most recent values
        prediction = np.mean(
            history[-window:]
        )

        predictions.append(prediction)

        # IMPORTANT:
        # Use iloc because test has a DatetimeIndex.
        # iloc accesses values by position.
        actual_value = test.iloc[i]

        # Add the actual value to history
        # for the next rolling forecast
        history.append(actual_value)

    return np.array(predictions)


# ==================================================
# PROCESS EACH PRODUCT
# ==================================================

all_forecasts = []

model_results = []

products = df[
    ["Product_ID", "Product_Name"]
].drop_duplicates()

print("\nStarting forecasting process...\n")


for _, product_info in products.iterrows():

    product_id = product_info["Product_ID"]
    product_name = product_info["Product_Name"]

    print("-" * 70)
    print(
        f"Processing: "
        f"{product_id} - {product_name}"
    )
    print("-" * 70)

    # ----------------------------------------------
    # FILTER PRODUCT DATA
    # ----------------------------------------------

    product_df = df[
        df["Product_ID"] == product_id
    ].copy()

    # ----------------------------------------------
    # CREATE DAILY DEMAND SERIES
    # ----------------------------------------------

    daily_demand = (
        product_df
        .groupby("Date")["Demand"]
        .sum()
        .asfreq("D")
        .fillna(0)
    )

    # ----------------------------------------------
    # TRAIN / TEST SPLIT
    # LAST 30 DAYS FOR TESTING
    # ----------------------------------------------

    train = daily_demand.iloc[:-30]

    test = daily_demand.iloc[-30:]

    # ----------------------------------------------
    # MOVING AVERAGE MODEL
    # ----------------------------------------------

    ma_predictions = moving_average_forecast(
        train=train,
        test=test,
        window=7
    )

    ma_mae, ma_rmse, ma_mape = (
        calculate_metrics(
            test,
            ma_predictions
        )
    )

    # ----------------------------------------------
    # HOLT-WINTERS MODEL
    # ----------------------------------------------

    try:

        hw_model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=30
        ).fit(
            optimized=True
        )

        hw_predictions = (
            hw_model.forecast(
                len(test)
            )
        )

        hw_mae, hw_rmse, hw_mape = (
            calculate_metrics(
                test,
                hw_predictions
            )
        )

    except Exception as e:

        print(
            f"Holt-Winters failed: {e}"
        )

        # Fall back to Moving Average
        hw_predictions = ma_predictions

        hw_mae = ma_mae
        hw_rmse = ma_rmse
        hw_mape = ma_mape

    # ----------------------------------------------
    # SELECT BEST MODEL
    # BASED ON RMSE
    # ----------------------------------------------

    if hw_rmse < ma_rmse:

        best_model_name = "Holt-Winters"

        best_predictions = hw_predictions

        best_mae = hw_mae
        best_rmse = hw_rmse
        best_mape = hw_mape

    else:

        best_model_name = "Moving Average"

        best_predictions = ma_predictions

        best_mae = ma_mae
        best_rmse = ma_rmse
        best_mape = ma_mape

    # ----------------------------------------------
    # STORE MODEL RESULTS
    # ----------------------------------------------

    model_results.append({

        "Product_ID": product_id,

        "Product_Name": product_name,

        "Moving_Average_MAE": round(
            ma_mae,
            2
        ),

        "Moving_Average_RMSE": round(
            ma_rmse,
            2
        ),

        "Moving_Average_MAPE": round(
            ma_mape,
            2
        ),

        "Holt_Winters_MAE": round(
            hw_mae,
            2
        ),

        "Holt_Winters_RMSE": round(
            hw_rmse,
            2
        ),

        "Holt_Winters_MAPE": round(
            hw_mape,
            2
        ),

        "Best_Model": best_model_name,

        "Best_MAE": round(
            best_mae,
            2
        ),

        "Best_RMSE": round(
            best_rmse,
            2
        ),

        "Best_MAPE": round(
            best_mape,
            2
        )
    })

    # ----------------------------------------------
    # TRAIN BEST MODEL ON FULL DATA
    # AND FORECAST NEXT 30 DAYS
    # ----------------------------------------------

    forecast_days = 30

    if best_model_name == "Holt-Winters":

        final_model = ExponentialSmoothing(
            daily_demand,
            trend="add",
            seasonal="add",
            seasonal_periods=30
        ).fit(
            optimized=True
        )

        future_forecast = final_model.forecast(
            forecast_days
        )

    else:

        # For Moving Average,
        # use the average of the last 7 days
        recent_values = (
            daily_demand
            .iloc[-7:]
            .mean()
        )

        future_forecast = np.repeat(
            recent_values,
            forecast_days
        )

    # ----------------------------------------------
    # ENSURE NO NEGATIVE FORECASTS
    # ----------------------------------------------

    future_forecast = np.maximum(
        future_forecast,
        0
    )

    # ----------------------------------------------
    # CREATE FUTURE DATES
    # ----------------------------------------------

    future_dates = pd.date_range(
        start=(
            daily_demand.index.max()
            + pd.Timedelta(days=1)
        ),
        periods=forecast_days,
        freq="D"
    )

    # ----------------------------------------------
    # STORE FORECAST RESULTS
    # ----------------------------------------------

    product_forecast = pd.DataFrame({

        "Date": future_dates,

        "Product_ID": product_id,

        "Product_Name": product_name,

        "Forecast_Demand": np.round(
            future_forecast,
            2
        ),

        "Selected_Model": best_model_name
    })

    all_forecasts.append(
        product_forecast
    )

    # ----------------------------------------------
    # CREATE FORECAST CHART
    # ----------------------------------------------

    plt.figure(
        figsize=(12, 6)
    )

    # Actual demand from the last 90 days
    plt.plot(
        daily_demand.index[-90:],
        daily_demand.values[-90:],
        label="Actual Demand"
    )

    # Model predictions for test period
    plt.plot(
        test.index,
        best_predictions,
        label=f"{best_model_name} Prediction"
    )

    # Future forecast
    plt.plot(
        future_dates,
        future_forecast,
        label="30-Day Forecast"
    )

    # Mark where future forecasting starts
    plt.axvline(
        x=daily_demand.index.max(),
        linestyle="--"
    )

    plt.title(
        f"Demand Forecast - {product_name}"
    )

    plt.xlabel("Date")

    plt.ylabel("Demand")

    plt.legend()

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    chart_file = (
        FORECAST_OUTPUT_DIR
        / f"{product_id}_forecast.png"
    )

    plt.savefig(
        chart_file,
        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------------

    print(
        f"Best Model: "
        f"{best_model_name}"
    )

    print(
        f"MAE: {best_mae:.2f}"
    )

    print(
        f"RMSE: {best_rmse:.2f}"
    )

    print(
        f"MAPE: {best_mape:.2f}%"
    )


# ==================================================
# SAVE ALL FORECASTS
# ==================================================

forecast_df = pd.concat(
    all_forecasts,
    ignore_index=True
)

forecast_output_file = (
    FORECAST_OUTPUT_DIR
    / "30_day_demand_forecast.csv"
)

forecast_df.to_csv(
    forecast_output_file,
    index=False
)


# ==================================================
# SAVE MODEL PERFORMANCE RESULTS
# ==================================================

model_results_df = pd.DataFrame(
    model_results
)

model_results_file = (
    FORECAST_OUTPUT_DIR
    / "model_performance.csv"
)

model_results_df.to_csv(
    model_results_file,
    index=False
)


# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("DEMAND FORECASTING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nForecast records generated: "
    f"{len(forecast_df):,}"
)

print(
    f"\nForecast saved to:"
)

print(
    forecast_output_file
)

print(
    f"\nModel performance saved to:"
)

print(
    model_results_file
)

print(
    f"\nForecast charts saved to:"
)

print(
    FORECAST_OUTPUT_DIR
)

print("\n" + "=" * 70)
print("MODEL SELECTION SUMMARY")
print("=" * 70)

print(
    model_results_df[
        [
            "Product_Name",
            "Best_Model",
            "Best_RMSE",
            "Best_MAPE"
        ]
    ].to_string(
        index=False
    )
)