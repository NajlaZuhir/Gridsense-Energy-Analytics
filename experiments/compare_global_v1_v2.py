"""Train and evaluate a global electricity forecasting model.

This script trains both the raw-value and client-normalized variants and saves
their metrics together for direct comparison.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from preprocessing import preprocess_data
from features import final_df
from train import train_xgboost
from evaluate import evaluate_forecast
from data_split import forecast_cols


# Configuration
SELECTED_CLIENTS = [
    "T282", "T39", "T106", "T201", "T279",
    "T7", "T248", "T136", "T316", "T317",
]

RAW_PATH = Path("data/raw/electricity_hourly_dataset.tsf")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("data/results")

DATE_VAL = "2014-01-01"
DATE_TEST = "2014-07-01"
TARGET_COL = "target_kw"

NORMALIZATION_MODES = (False, True)

LEVEL_FEATURES = [
    "lag_24h",
    "lag_48h",
    "lag_168h",
    "previous_day_mean",
]
SCALE_FEATURES = ["previous_day_std"]


def prepare_global_dataset(df, feature_cols):
    df = df.copy()

    if "timestamp" not in df.columns:
        if df.index.name == "timestamp":
            df = df.reset_index()
        else:
            raise ValueError("Timestamp column or index not found.")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["meter_id"].isin(SELECTED_CLIENTS)].copy()
    df = df.sort_values(["meter_id", "timestamp"])

    required_cols = feature_cols + [TARGET_COL, "meter_id", "timestamp"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    df = df.dropna(subset=required_cols).copy()

    meter_dummies = pd.get_dummies(
        df["meter_id"],
        prefix="meter",
        dtype=int,
    )
    dummy_cols = [f"meter_{meter_id}" for meter_id in SELECTED_CLIENTS]
    meter_dummies = meter_dummies.reindex(
        columns=dummy_cols,
        fill_value=0,
    )

    X = pd.concat(
        [
            df[feature_cols].reset_index(drop=True),
            meter_dummies.reset_index(drop=True),
        ],
        axis=1,
    )
    y = df[TARGET_COL].reset_index(drop=True)
    metadata = df[["timestamp", "meter_id"]].reset_index(drop=True)
    return X, y, metadata


def global_data_split(X, y, metadata):
    train_mask = metadata["timestamp"] < DATE_VAL
    val_mask = (
        (metadata["timestamp"] >= DATE_VAL)
        & (metadata["timestamp"] < DATE_TEST)
    )
    test_mask = metadata["timestamp"] >= DATE_TEST

    return (
        X.loc[train_mask].reset_index(drop=True),
        y.loc[train_mask].reset_index(drop=True),
        X.loc[val_mask].reset_index(drop=True),
        y.loc[val_mask].reset_index(drop=True),
        X.loc[test_mask].reset_index(drop=True),
        y.loc[test_mask].reset_index(drop=True),
        metadata.loc[train_mask].reset_index(drop=True),
        metadata.loc[val_mask].reset_index(drop=True),
        metadata.loc[test_mask].reset_index(drop=True),
    )


def fit_client_scalers(y_train, meta_train):
    client_stats = {}

    for meter_id in SELECTED_CLIENTS:
        client_values = y_train.loc[meta_train["meter_id"] == meter_id]
        if client_values.empty:
            raise ValueError(f"No training data found for {meter_id}.")

        std = float(client_values.std(ddof=0))
        client_stats[meter_id] = {
            "mean": float(client_values.mean()),
            "std": std if std != 0 else 1.0,
        }

    return client_stats


def normalize_features(X, metadata, client_stats):
    X_normalized = X.copy()

    for meter_id in SELECTED_CLIENTS:
        mask = metadata["meter_id"] == meter_id
        mean = client_stats[meter_id]["mean"]
        std = client_stats[meter_id]["std"]

        for col in LEVEL_FEATURES:
            if col in X_normalized.columns:
                X_normalized.loc[mask, col] = (
                    X_normalized.loc[mask, col] - mean
                ) / std

        for col in SCALE_FEATURES:
            if col in X_normalized.columns:
                X_normalized.loc[mask, col] = (
                    X_normalized.loc[mask, col] / std
                )

    return X_normalized


def normalize_target(y, metadata, client_stats):
    y_normalized = y.copy()

    for meter_id in SELECTED_CLIENTS:
        mask = metadata["meter_id"] == meter_id
        mean = client_stats[meter_id]["mean"]
        std = client_stats[meter_id]["std"]
        y_normalized.loc[mask] = (y_normalized.loc[mask] - mean) / std

    return y_normalized


def inverse_normalize_predictions(predictions, metadata, client_stats):
    predictions_kw = np.asarray(predictions, dtype=float).copy()
    meter_values = metadata["meter_id"].to_numpy()

    for meter_id in SELECTED_CLIENTS:
        mask = meter_values == meter_id
        mean = client_stats[meter_id]["mean"]
        std = client_stats[meter_id]["std"]
        predictions_kw[mask] = predictions_kw[mask] * std + mean

    return predictions_kw


def calculate_metrics(y_true, y_pred):
    return evaluate_forecast(
        np.asarray(y_true, dtype=float),
        np.asarray(y_pred, dtype=float),
    )


def evaluate_per_client(y_true, y_pred, metadata, period, mode):
    results = []
    y_pred = np.asarray(y_pred)

    for meter_id in SELECTED_CLIENTS:
        mask = metadata["meter_id"] == meter_id
        if not mask.any():
            raise ValueError(f"No {period} observations found for {meter_id}.")

        client_metrics = calculate_metrics(
            y_true.loc[mask],
            y_pred[mask.to_numpy()],
        )
        results.append({
            "meter_id": meter_id,
            "period": period,
            "mode": mode,
            **client_metrics,
        })

    return results


def run_global_pipeline(df, feature_cols, use_normalization):
    print("\nPreparing global dataset...")
    X, y, metadata = prepare_global_dataset(df, feature_cols)
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        meta_train, meta_val, meta_test,
    ) = global_data_split(X, y, metadata)

    print("\nGlobal dataset shapes:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    mode = "normalized" if use_normalization else "raw"
    if use_normalization:
        print("\nCalculating client normalization statistics...")
        client_stats = fit_client_scalers(y_train, meta_train)
        X_train_model = normalize_features(X_train, meta_train, client_stats)
        X_val_model = normalize_features(X_val, meta_val, client_stats)
        X_test_model = normalize_features(X_test, meta_test, client_stats)
        y_train_model = normalize_target(y_train, meta_train, client_stats)
        y_val_model = normalize_target(y_val, meta_val, client_stats)
    else:
        print("\nUsing raw client values (V1 mode)...")
        client_stats = {}
        X_train_model = X_train
        X_val_model = X_val
        X_test_model = X_test
        y_train_model = y_train
        y_val_model = y_val

    print("\nTraining validation model...")
    validation_model = train_xgboost(X_train_model, y_train_model)
    val_predictions = validation_model.predict(X_val_model)

    if use_normalization:
        val_predictions = inverse_normalize_predictions(
            val_predictions,
            meta_val,
            client_stats,
        )

    print("\nTraining final global model...")
    X_train_final = pd.concat([X_train_model, X_val_model], ignore_index=True)
    y_train_final = pd.concat([y_train_model, y_val_model], ignore_index=True)
    final_model = train_xgboost(X_train_final, y_train_final)

    print("\nEvaluating final global model...")
    test_predictions = final_model.predict(X_test_model)
    if use_normalization:
        test_predictions = inverse_normalize_predictions(
            test_predictions,
            meta_test,
            client_stats,
        )

    client_results = pd.DataFrame(
        evaluate_per_client(
            y_val, val_predictions, meta_val, "validation", mode
        )
        + evaluate_per_client(
            y_test, test_predictions, meta_test, "test", mode
        )
    )

    overall_results = []
    for period, actual, predicted in [
        ("validation", y_val, val_predictions),
        ("test", y_test, test_predictions),
    ]:
        overall_metrics = calculate_metrics(actual, predicted)
        period_results = client_results[client_results["period"] == period]
        overall_results.append({
            "mode": mode,
            "period": period,
            "pooled_MAE": overall_metrics["MAE"],
            "pooled_RMSE": overall_metrics["RMSE"],
            "pooled_WAPE": overall_metrics["WAPE"],
            "macro_MAE": round(period_results["MAE"].mean(), 3),
            "macro_RMSE": round(period_results["RMSE"].mean(), 3),
            "macro_WAPE": round(period_results["WAPE"].mean(), 2),
        })
    overall_df = pd.DataFrame(overall_results)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if use_normalization:
        model_path = MODEL_DIR / "global_xgboost_v2.json"
        feature_path = MODEL_DIR / "global_features_v2.json"
    else:
        model_path = MODEL_DIR / "global_xgboost.json"
        feature_path = MODEL_DIR / "global_features.json"

    final_model.save_model(str(model_path))
    with open(feature_path, "w") as feature_file:
        json.dump(list(X.columns), feature_file, indent=4)

    if use_normalization:
        stats_path = MODEL_DIR / "global_normalization_stats.json"
        with open(stats_path, "w") as stats_file:
            json.dump(client_stats, stats_file, indent=4)
        print(f"Normalization statistics saved to: {stats_path}")

    print("\nPer-client global model results:")
    print(client_results.to_string(index=False))
    print("\nOverall global model results:")
    print(overall_df.to_string(index=False))
    print(f"\nModel saved to: {model_path}")
    print(f"Features saved to: {feature_path}")
    return client_results, overall_df


if __name__ == "__main__":
    print("Preprocessing electricity dataset...")
    df = preprocess_data(RAW_PATH)
    print("Generating forecasting features...")
    df = final_df(df)

    all_client_results = []
    all_overall_results = []
    for use_normalization in NORMALIZATION_MODES:
        client_results, overall_results = run_global_pipeline(
            df,
            feature_cols=forecast_cols,
            use_normalization=use_normalization,
        )
        all_client_results.append(client_results)
        all_overall_results.append(overall_results)

    combined_client_results = pd.concat(
        all_client_results,
        ignore_index=True,
    )
    combined_overall_results = pd.concat(
        all_overall_results,
        ignore_index=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined_client_results.to_csv(
        RESULTS_DIR / "global_combined_forecasting_metrics.csv",
        index=False,
    )
    combined_overall_results.to_csv(
        RESULTS_DIR / "global_combined_overall_metrics.csv",
        index=False,
    )
    print("\nCombined metrics saved to:")
    print(RESULTS_DIR / "global_combined_forecasting_metrics.csv")
    print(RESULTS_DIR / "global_combined_overall_metrics.csv")
