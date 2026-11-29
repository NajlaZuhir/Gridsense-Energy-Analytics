"""8) Main execution script for the electricity forecasting pipeline"""

import argparse
from pathlib import Path

import pandas as pd

from global_forecast import predict_saved_global, run_global_forecast_experiment
from per_client_forecast import (
    predict_saved_per_client,
    run_per_client_forecast_experiment,
)
from anomalies import run_anomaly_experiment
from data_split import SELECTED_CLIENTS
from evaluate import evaluate_forecast
from explain import run_explain_experiment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train, predict, detect anomalies, or explain electricity forecasts."
    )
    parser.add_argument(
        "--mode",
        choices=["per-client", "global", "predict", "anomalies", "explain", "all"],
        default="all",
        help="Operation to run.",
    )
    parser.add_argument(
        "--meter-id",
        default=None,
        help=(
            "Required for predict. Optional for per-client, anomalies, and explain. "
            "Anomaly and explain modes default to T1. "
            "All mode uses the first selected meter for anomaly detection and SHAP."
        ),
    )
    parser.add_argument(
        "--model",
        choices=["per-client", "global"],
        default="per-client",
        help="Saved model to use in predict mode (default: per-client).",
    )
    args = parser.parse_args()
    if args.mode == "predict" and not args.meter_id:
        parser.error("--mode predict requires --meter-id")
    return args


def predict_meter(model_type, meter_id, history):
    if model_type == "global":
        return predict_saved_global(meter_id, history)
    return predict_saved_per_client(meter_id, history.tail(168))


def print_backtest_metrics(model_type, meter_id, history, forecast_start):
    backtest_start = forecast_start - pd.Timedelta(days=1)
    backtest_hours = pd.date_range(backtest_start, periods=24, freq="h")
    actual = history["consumption_kw"].reindex(backtest_hours)
    if actual.isna().any():
        print("\nBacktest metrics unavailable. The previous day has missing readings.")
        return

    prior_history = history.loc[history.index < backtest_start]
    try:
        backtest = predict_meter(model_type, meter_id, prior_history)
    except ValueError as error:
        print(f"\nBacktest metrics unavailable. {error}")
        return

    if not backtest.index.equals(backtest_hours):
        print("\nBacktest metrics unavailable. Forecast hours do not match the observed day.")
        return

    metrics = evaluate_forecast(actual, backtest["predicted_kw"])
    wape = "N/A" if pd.isna(metrics["WAPE"]) else f'{metrics["WAPE"]:.2f}%'
    print(f"\nBacktest for {backtest_start.date()} (24 observed hours)")
    print(f'MAE   {metrics["MAE"]:.3f} kW')
    print(f'RMSE  {metrics["RMSE"]:.3f} kW')
    print(f"WAPE  {wape}")


def main():
    args = parse_args()

    if args.mode == "predict":
        try:
            history = pd.read_parquet(
                "data/processed/cleaned_electricity_hourly_dataset.parquet",
                columns=["consumption_kw"],
                filters=[("meter_id", "==", args.meter_id)],
            ).sort_index()
            completed_day_ends = history.index[history.index.hour == 23]
            if completed_day_ends.empty:
                raise ValueError(f"No completed day found for meter {args.meter_id}.")

            history = history.loc[:completed_day_ends[-1]]
            forecast = predict_meter(args.model, args.meter_id, history)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(str(error)) from None

        forecast = forecast.rename_axis("timestamp")
        print(forecast.to_string())
        print_backtest_metrics(args.model, args.meter_id, history, forecast.index[0])

        model_label = args.model.replace("-", "_")
        forecast_path = Path("data/results") / f"{args.meter_id}_{model_label}_forecast.csv"
        forecast_path.parent.mkdir(parents=True, exist_ok=True)
        forecast.to_csv(forecast_path)
        print(f"\nForecast saved to {forecast_path}")
        return

    if args.mode in ("per-client", "all"):
        run_per_client_forecast_experiment(meter_id=args.meter_id)

    if args.mode in ("global", "all"):
        run_global_forecast_experiment()

    default_meter = SELECTED_CLIENTS[0] if args.mode == "all" else "T1"
    analysis_meter = args.meter_id or default_meter

    if args.mode in ("anomalies", "all"):
        run_anomaly_experiment(meter_id=analysis_meter)

    if args.mode in ("explain", "all"):
        try:
            run_explain_experiment(meter_id=analysis_meter)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()