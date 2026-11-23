import argparse

from global_forecast import run_global_forecast_experiment
from per_client_forecast import run_per_client_forecast_experiment
from anomalies import run_anomaly_experiment
from explain import run_explain_experiment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run per-client or global electricity forecasting."
    )
    parser.add_argument(
        "--mode",
        choices=["per-client", "global", "anomalies", "explain", "all"],
        default="all",
        help="Forecasting pipeline to run.",
    )
    parser.add_argument(
        "--meter-id",
        default="T1",
        help="Meter ID used by anomaly and explain modes.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode in ("per-client", "all"):
        run_per_client_forecast_experiment()

    if args.mode in ("global", "all"):
        run_global_forecast_experiment()

    if args.mode in ("anomalies", "all"):
        run_anomaly_experiment(meter_id=args.meter_id)

    if args.mode in ("explain", "all"):
        run_explain_experiment(meter_id=args.meter_id)


if __name__ == "__main__":
    main()