"""4.1) Per-client forecasting"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from pathlib import Path

from data_split import forecast_cols, per_client_forecast_split
from preprocessing import preprocess_data
from features import final_df
from train import (
    save_model,
    train_validation_and_final_models,
)
from data_split import SELECTED_CLIENTS
from evaluate import evaluate_forecast


def build_next_24h_features(data):
    """Build forecasting features from completed daily history."""

    data = data.copy()

    # Support timestamp as column or index
    if "timestamp" in data.columns:
        data["timestamp"] = pd.to_datetime(data["timestamp"])
        data = data.set_index("timestamp")

    data = data.sort_index()

    # Validate data
    if len(data) < 168:
        raise ValueError("At least 168 hourly readings required.")

    if data.index.has_duplicates:
        raise ValueError("Duplicate timestamps detected.")

    if data["consumption_kw"].isna().any():
        raise ValueError("Missing consumption readings detected.")

    if not data.index.to_series().diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError("Readings must be consecutive hourly data.")

    if data.index[-1].hour != 23:
        raise ValueError(
            "Forecast requires the final hour (23:00) of a completed day."
        )

    # Last completed day
    yesterday = data["consumption_kw"].iloc[-24:]

    # Generate next 24 hourly timestamps
    future_index = pd.date_range(
        start=data.index[-1] + pd.Timedelta(hours=1),
        periods=24,
        freq="h"
    )

    future = pd.DataFrame(index=future_index)

    # 1. Calendar features
    future["hour"] = future.index.hour
    future["day_of_week"] = future.index.dayofweek
    future["month"] = future.index.month
    future["is_weekend"] = (
        future.index.dayofweek >= 5
    ).astype(int)

    # 2. Lag features
    future["lag_24h"] = data["consumption_kw"].iloc[-24:].values
    future["lag_48h"] = data["consumption_kw"].iloc[-48:-24].values
    future["lag_168h"] = data["consumption_kw"].iloc[-168:-144].values

    # 3. Previous-day statistics
    future["previous_day_mean"] = yesterday.mean()
    future["previous_day_std"] = yesterday.std()

    return future


def forecast_next_24h(model, data, feature_cols):
    future = build_next_24h_features(data)
    future["predicted_kw"] = model.predict(future[feature_cols])
    return future[["predicted_kw"]]


def predict_saved_per_client(meter_id, history):
    model_path = Path("models") / f"{meter_id}_xgboost.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"No saved model for {meter_id} at {model_path}.")

    model = XGBRegressor()
    model.load_model(model_path)
    return forecast_next_24h(model, history, forecast_cols)


def run_train_per_client(
    df,
    feature_cols=forecast_cols,
    target_col="target_kw",
    date_val="2014-01-01",
    date_test="2014-07-01",
    meter_id="T1",
):
    X_train, y_train, X_val, y_val, X_test, y_test = (
        per_client_forecast_split(
            df,
            feature_cols,
            target_col,
            date_val,
            date_test,
        )
    )

    _, val_predictions, final_model = train_validation_and_final_models(
        X_train,
        y_train,
        X_val,
        y_val,
    )

    val_metrics = evaluate_forecast(y_val, val_predictions)
    test_predictions = final_model.predict(X_test)
    test_metrics = evaluate_forecast(y_test, test_predictions)

    save_model(final_model, meter_id=meter_id)

    print(f"{meter_id} Validation Metrics: {val_metrics}")
    print(f"{meter_id} Test Metrics: {test_metrics}")

    return {
        "meter_id": meter_id,
        "val_MAE": val_metrics["MAE"],
        "val_RMSE": val_metrics["RMSE"],
        "test_MAE": test_metrics["MAE"],
        "test_RMSE": test_metrics["RMSE"],
    }



def run_per_client_forecast_experiment(
    raw_path="data/raw/electricity_hourly_dataset.tsf",
    meter_id=None,
):
    df = preprocess_data(raw_path)
    df = final_df(df)

    all_metrics = []
    meter_ids = [meter_id] if meter_id is not None else SELECTED_CLIENTS
    for selected_meter_id in meter_ids:
        meter_df = df[df["meter_id"] == selected_meter_id].copy()
        if meter_df.empty:
            raise ValueError(f"No records found for meter {selected_meter_id}.")

        print(f"\nRunning ML pipeline for meter: {selected_meter_id}")
        metrics = run_train_per_client(
            meter_df,
            meter_id=selected_meter_id,
        )
        all_metrics.append(metrics)

    results_df = pd.DataFrame(all_metrics)
    prefix = f"{meter_id}_" if meter_id is not None else ""
    results_path = Path("data/results") / f"{prefix}per_client_forecasting_metrics.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path, index=False)

    print("\nPer-client forecasting results:")
    print(results_df.to_string(index=False))
    print(f"\nMetrics saved to {results_path}")
    return results_df


if __name__ == "__main__":

    # Load historical dataset
    df = pd.read_parquet(
        "data/processed/T1_electricity_hourly_dataset.parquet"
    )

    # Select an historical forecast date for testing
    if "timestamp" not in df.columns:
        df = df.reset_index()

    history = df[
        df["timestamp"] < "2014-08-15"
    ][["timestamp", "consumption_kw"]].copy()

    # Load trained XGBoost model
    model = XGBRegressor()
    model.load_model("models/T1_xgboost.json")

    # Generate forecast
    forecast = forecast_next_24h(
        model=model,
        data=history,
        feature_cols=forecast_cols
    )

    print(forecast)
    print("Forecast hours:", len(forecast))
