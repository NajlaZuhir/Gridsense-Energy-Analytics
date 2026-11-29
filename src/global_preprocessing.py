"""1.2) Global preprocessing pipeline"""

import numpy as np
import pandas as pd

from data_split import SELECTED_CLIENTS

from preprocessing import preprocess_data
from features import final_df


TARGET_COL = "target_kw"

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


def calculate_consumption_stats(readings):
    std = float(readings.std(ddof=0))
    return {"mean": float(readings.mean()), "std": std if std != 0 else 1.0}


def fit_client_scalers(y_train, meta_train):
    client_stats = {}

    for meter_id in SELECTED_CLIENTS:
        client_values = y_train.loc[meta_train["meter_id"] == meter_id]
        if client_values.empty:
            raise ValueError(f"No training data found for {meter_id}.")

        client_stats[meter_id] = calculate_consumption_stats(client_values)

    return client_stats


def normalize_features(X, metadata, client_stats):
    X_normalized = X.copy()

    for meter_id, stats in client_stats.items():
        mask = metadata["meter_id"] == meter_id
        mean = stats["mean"]
        std = stats["std"]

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

    for meter_id, stats in client_stats.items():
        mask = meter_values == meter_id
        mean = stats["mean"]
        std = stats["std"]
        predictions_kw[mask] = predictions_kw[mask] * std + mean

    return predictions_kw


def run_global_preprocessing_pipeline(file_path):
    raw_data = preprocess_data(file_path)
    df_global = final_df(raw_data)
    return df_global





