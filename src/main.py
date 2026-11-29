"""8) Main execution script for the electricity forecasting pipeline"""

import argparse

import pandas as pd

from global_forecast import predict_saved_global, run_global_forecast_experiment
from per_client_forecast import (
    predict_saved_per_client,
    run_per_client_forecast_experiment,
)
from anomalies import run_anomaly_experiment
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
            "Anomaly and explain modes default to T1."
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

            history = history.loc[:completed_day_ends[-1]].tail(168)
            predict = (
                predict_saved_global if args.model == "global" else predict_saved_per_client
            )
            forecast = predict(args.meter_id, history)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(str(error)) from None

        print(forecast.rename_axis("timestamp").to_string())
        return

    if args.mode in ("per-client", "all"):
        run_per_client_forecast_experiment(meter_id=args.meter_id)

    if args.mode in ("global", "all"):
        run_global_forecast_experiment()

    if args.mode in ("anomalies", "all"):
        run_anomaly_experiment(meter_id=args.meter_id or "T1")

    if args.mode in ("explain", "all"):
        run_explain_experiment(meter_id=args.meter_id or "T1")


if __name__ == "__main__":
    main()