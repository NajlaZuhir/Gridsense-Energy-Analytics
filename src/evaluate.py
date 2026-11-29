"""5) Evaluation of forecasting models"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_forecast(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred, dtype=float)
    actual_total = np.sum(np.abs(y_true_array))
    wape = np.nan if actual_total == 0 else (
        np.sum(np.abs(y_true_array - y_pred_array)) / actual_total * 100
    )

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "WAPE": round(wape, 2)
    }


def calculate_metrics(y_true, y_pred):
    return evaluate_forecast(
        np.asarray(y_true, dtype=float),
        np.asarray(y_pred, dtype=float),
    )


def evaluate_per_client(
    y_true,
    y_pred,
    metadata,
    meter_ids,
    period,
    mode=None,
):
    results = []
    y_pred = np.asarray(y_pred)

    for meter_id in meter_ids:
        mask = metadata["meter_id"] == meter_id
        if not mask.any():
            raise ValueError(
                f"No {period} observations found for {meter_id}."
            )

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