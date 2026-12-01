# Gridsense-Energy-Analytics
Machine learning-powered electricity consumption analytics. Forecast hourly electricity consumption 24 hours ahead with XGBoost, flag unusual readings with Isolation Forest, and explain forecasts with SHAP.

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

| Task | Command |
| --- | --- |
| Train separate models for all 10 selected meters | `python src/main.py --mode per-client` |
| Train one meter from the dataset. Pass `--meter-id`| `python src/main.py --mode per-client --meter-id T39` |
| Train the shared Global model for 10 selected representative meters | `python src/main.py --mode global` |
| Forecast with the saved Global model for a meter | `python src/main.py --mode predict --model global --meter-id T39` |
| Detect anomalies for a meter | `python src/main.py --mode anomalies --meter-id T39` |
| Explain a saved per-meter model | `python src/main.py --mode explain --meter-id T39` |
| Train both model types, detect anomalies, and run SHAP | `python src/main.py --mode all` |


