# Gridsense-Energy-Analytics
Machine learning-powered electricity consumption analytics featuring 24-hour forecasting, anomaly detection, and SHAP-based explainability.

## Technology Stack

- **Language:** Python
- **Data processing:** Pandas
- **Numerical computing:** NumPy
- **Machine learning:** scikit-learn
- **Forecasting model:** XGBoost
- **Anomaly detection:** Isolation Forest
- **Model explainability:** SHAP
- **Data formats:** TSF, CSV, and Parquet via PyArrow
- **Visualization:** Matplotlib and Plotly in the Jupyter notebooks
- **Development environment:** Jupyter Notebook and Python CLI

## Representative Meter Selection and Global Training

We built consumption profiles for 321 meters using readings before January 2014. The profiles summarize usage level, variability, and the share of zero readings. After log-transforming skewed features and standardizing the profiles, we used K-means to form 10 clusters and selected the actual meter closest to each cluster centroid. The selection process is documented in the [multi-client experiment notebook](experiments/Multi_client_Experiments.ipynb).

We trained one shared XGBoost model on the 10 representative meters. Global V1 used raw consumption in kW. Global V2 uses each meter's training-period mean and standard deviation to normalize its consumption features and target so meters with higher loads have less influence on the shared training objective. Predictions are converted back to kW for evaluation.

## Results & Model Comparison

We evaluated both global model versions and the individual XGBoost models using chronological training, validation, and test splits for the 10 representative meters. Global V2 improved on Global V1. On the test set, Global V2 had lower MAE than the corresponding individual model for 3 of the 10 meters, while individual models had lower MAE for the other 7.

This comparison covers the 10 training meters. Forecasting for other meters is supported by the CLI, but performance on unseen meters was outside the original experiment.

## Project Structure

```text
src/
├── main.py                       # CLI entry point
├── preprocessing.py              # Raw TSF loading, cleaning, and validation
├── features.py                   # Forecasting and anomaly feature engineering
├── data_split.py                 # Per-client, global, and anomaly data splits
├── train.py                      # Shared XGBoost model creation and retraining
├── evaluate.py                   # Shared forecasting metrics
├── per_client_forecast.py        # Component 1 — Electricity Consumption Forecasting - Per-client training and 24-hour forecasting
├── global_preprocessing.py       # Global dataset preparation and normalization
├── global_forecast.py            # Component 1 — Electricity Consumption Forecasting - Normalized global pipeline
├── anomalies.py                  # Component 2 — Anomaly Detection - with Isolation Forest
└── explain.py                    # Component 3 — Explainable AI - SHAP model explanations
```

## Run the Project

Run a specific pipeline:

```powershell
python src/main.py --mode per-client
python src/main.py --mode per-client --meter-id T39
python src/main.py --mode global
python src/main.py --mode anomalies --meter-id T39
python src/main.py --mode explain --meter-id T39
```

Run every pipeline:

```powershell
python src/main.py --mode all
```

The per-client pipeline trains one model per selected meter by default. Pass `--meter-id` to train one meter from the dataset. The global pipeline trains normalized models across all selected meters. Anomaly detection and SHAP explanations can be run for a specific meter using `--meter-id`. Standalone anomaly and explain modes default to `T1`. With no meter specified, `--mode all` uses the first selected meter for anomalies and SHAP, so a saved forecasting model is available from the training stage.

### Forecast with a saved model

```powershell
python src/main.py --mode predict --model per-client --meter-id T6
python src/main.py --mode predict --model global --meter-id T6
```

Prediction uses the cleaned Parquet file from training and prints 24 hourly predictions in kW after the latest completed day for the meter. The per-client option requires the saved model for that meter. The global option reuses the saved Global V2 model. For meters seen during training, it uses their saved normalization stats. For other meters, it calculates those stats from readings through the forecast cutoff and sets all meter ID indicators to zero. The original experiment evaluated the training meters.

Both prediction modes also report MAE, RMSE, and WAPE for a separate 24-hour backtest on the latest observed day, using only readings before that day to generate its forecast. WAPE is unavailable when total observed usage is zero.

Outputs for a single meter use its ID as a filename prefix. For example, `data/results/` can contain `T6_per_client_forecasting_metrics.csv`, `T6_per_client_forecast.csv`, `T6_global_forecast.csv`, `T6_anomaly_results.csv`, and `T6_shap_explanations.csv`. The saved per-client model follows the same convention in `models/T6_xgboost.json`. Rerunning the same operation for the same meter replaces its output. Shared models and reports covering multiple meters keep their existing names.
