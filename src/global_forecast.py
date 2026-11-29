""" 4.2) Global forecasting pipeline """
from pathlib import Path
import json

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from data_split import forecast_cols, global_forecast_split
from global_preprocessing import (
    calculate_consumption_stats,
    fit_client_scalers,
    inverse_normalize_predictions,
    normalize_features,
    normalize_target,
    prepare_global_dataset,
)
from per_client_forecast import build_next_24h_features
from train import save_model, train_validation_and_final_models
from evaluate import calculate_metrics, evaluate_per_client
from data_split import SELECTED_CLIENTS


MODEL_DIR = Path("models")
RESULTS_DIR = Path("data/results")

def run_global_pipeline(df, feature_cols):
    print("\nPreparing global dataset...")
    X, y, metadata = prepare_global_dataset(df, feature_cols)
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        meta_train, meta_val, meta_test,
    ) = global_forecast_split(X, y, metadata)

    print("\nGlobal dataset shapes:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    mode = "normalized"
    print("\nCalculating client normalization statistics...")
    client_stats = fit_client_scalers(y_train, meta_train)
    X_train_model = normalize_features(X_train, meta_train, client_stats)
    X_val_model = normalize_features(X_val, meta_val, client_stats)
    X_test_model = normalize_features(X_test, meta_test, client_stats)
    y_train_model = normalize_target(y_train, meta_train, client_stats)
    y_val_model = normalize_target(y_val, meta_val, client_stats)

    print("\nTraining validation and final models...")
    _, val_predictions, final_model = train_validation_and_final_models(
        X_train_model,
        y_train_model,
        X_val_model,
        y_val_model,
    )

    val_predictions = inverse_normalize_predictions(
        val_predictions,
        meta_val,
        client_stats,
    )

    print("\nEvaluating final global model...")
    test_predictions = final_model.predict(X_test_model)
    test_predictions = inverse_normalize_predictions(
        test_predictions,
        meta_test,
        client_stats,
    )

    client_results = pd.DataFrame(
        evaluate_per_client(
            y_val,
            val_predictions,
            meta_val,
            SELECTED_CLIENTS,
            "validation",
            mode,
        )
        + evaluate_per_client(
            y_test,
            test_predictions,
            meta_test,
            SELECTED_CLIENTS,
            "test",
            mode,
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

    model_path = MODEL_DIR / "global_xgboost_v2.json"
    feature_path = MODEL_DIR / "global_features_v2.json"

    save_model(
        final_model,
        model_name="global_xgboost_v2.json",
    )
    with open(feature_path, "w") as feature_file:
        json.dump(list(X.columns), feature_file, indent=4)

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



def run_global_forecast_experiment(
    raw_path="data/raw/electricity_hourly_dataset.tsf",
):
    from global_preprocessing import run_global_preprocessing_pipeline

    df = run_global_preprocessing_pipeline(raw_path)

    client_results, overall_results = run_global_pipeline(
        df,
        feature_cols=forecast_cols,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    client_results.to_csv(
        RESULTS_DIR / "global_v2_forecasting_metrics.csv",
        index=False,
    )
    overall_results.to_csv(
        RESULTS_DIR / "global_v2_overall_metrics.csv",
        index=False,
    )

    print("\nGlobal metrics saved to:")
    print(RESULTS_DIR / "global_v2_forecasting_metrics.csv")
    print(RESULTS_DIR / "global_v2_overall_metrics.csv")
    return client_results, overall_results


def predict_saved_global(meter_id, history):
    model_path = MODEL_DIR / "global_xgboost_v2.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"No saved global model at {model_path}.")

    with (MODEL_DIR / "global_normalization_stats.json").open() as stats_file:
        client_stats = json.load(stats_file)

    with (MODEL_DIR / "global_features_v2.json").open() as feature_file:
        feature_order = json.load(feature_file)

    if "timestamp" in history.columns:
        history = history.sort_values("timestamp")
    else:
        history = history.sort_index()

    future = build_next_24h_features(history.tail(168))
    meter_stats = client_stats.get(meter_id)
    if meter_stats is None:
        meter_stats = calculate_consumption_stats(history["consumption_kw"])
    prediction_stats = {meter_id: meter_stats}

    # Unseen meters have no matching identity feature, so all meter flags are zero.
    for column in feature_order:
        if column.startswith("meter_"):
            future[column] = int(column == f"meter_{meter_id}")

    metadata = pd.DataFrame({"meter_id": meter_id}, index=future.index)
    features = normalize_features(future[feature_order], metadata, prediction_stats)

    model = XGBRegressor()
    model.load_model(model_path)
    predictions = inverse_normalize_predictions(
        model.predict(features), metadata, prediction_stats
    )
    return pd.DataFrame({"predicted_kw": predictions}, index=future.index)


if __name__ == "__main__":
    run_global_forecast_experiment()