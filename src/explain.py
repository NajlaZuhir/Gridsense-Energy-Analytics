"""7) Explainability of forecasting models using SHAP"""

import shap
import pandas as pd
from data_split import forecast_cols
from features import DEFAULT_FEATURES_PATH, load_meter_features
from pathlib import Path
from xgboost import XGBRegressor
import numpy as np



def explain_forecast(model, features = forecast_cols):
    """
    Generate SHAP explanations for electricity load forecasts.

    Parameters:
        model: Trained XGBoost model
        features: DataFrame containing the 9 forecasting features

    Returns:
        DataFrame with predictions and SHAP contributions
    """

    # Initialize SHAP
    explainer = shap.TreeExplainer(model)

    # Calculate predictions
    predictions = model.predict(features)

    # Calculate SHAP values
    shap_values = explainer(features)

    # Create results
    results = pd.DataFrame(
        shap_values.values,
        index=features.index,
        columns=[f"shap_{col}" for col in features.columns]
    )

    results["predicted_kw"] = predictions
    results["base_value_kw"] = shap_values.base_values

    # Reconstruct predictions using SHAP values
    reconstructed = (
        results["base_value_kw"]
        + results[[f"shap_{col}" for col in features.columns]].sum(axis=1)
    )

    # Verify
    if not np.allclose(
        reconstructed,
        results["predicted_kw"],
        rtol=1e-4,
        atol=1e-3
    ):
        raise ValueError("SHAP reconstruction check failed!")

    print("SHAP reconstruction check passed!")

    return results


def run_explain_experiment(
    data_path=DEFAULT_FEATURES_PATH,
    model_path=None,
    meter_id="T1",
):
    if model_path is None:
        model_path = Path("models") / f"{meter_id}_xgboost.json"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"No saved model for {meter_id} at {model_path}. "
                f"Run python src/main.py --mode per-client --meter-id {meter_id} first."
            )

    df = load_meter_features(data_path, meter_id)

    if "timestamp" not in df.columns:
        df = df.reset_index()

    if df.empty:
        raise ValueError(f"No records found for meter {meter_id}.")

    missing_cols = [
        col for col in forecast_cols
        if col not in df.columns
    ]
    if missing_cols:
        raise ValueError(f"Missing forecasting features: {missing_cols}")

    feature_cols = forecast_cols
    features = df[feature_cols]

    if features.empty:
        raise ValueError(
            f"No forecasting rows available for meter {meter_id}."
        )

    xgb_model = XGBRegressor()
    xgb_model.load_model(model_path)

    shap_results = explain_forecast(xgb_model, features)
    print("SHAP explanations generated successfully.")
    print(shap_results.head())

    shap_results_path = Path("data/results") / f"{meter_id}_shap_explanations.csv"
    shap_results_path.parent.mkdir(parents=True, exist_ok=True)
    shap_results.to_csv(shap_results_path, index=True)
    print(f"SHAP explanations saved to {shap_results_path}")
    return shap_results


if __name__ == "__main__":
    run_explain_experiment()